"""由光照和温度预报估计天气状态，用状态混合分布的中位数预测功率。"""

from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit, ndtr, softmax

SLOTS = np.arange(96)
PHASE = 2 * np.pi * SLOTS / 96
HARMONICS = np.column_stack([np.cos(PHASE), np.sin(PHASE)])


def daily(frame, name):
    return frame[name].to_numpy(dtype=float).reshape(-1, 96)


def season(frame):
    angle = (frame.time.dt.dayofyear.to_numpy()[::96] - 1) * (2 * np.pi / 365)
    return np.column_stack([np.ones(len(angle)), np.sin(angle), np.cos(angle)])


def daylight(basis, params):
    # 白昼长度以 15 分钟为单位，用一年周期的正弦、余弦拟合。
    length = (basis @ params[:3])[:, None]
    distance = (SLOTS - params[3]) / length
    curve = np.cos(np.pi * np.clip(distance, -0.5, 0.5)) ** params[4]
    return curve, length


def decompose(ghi, temp, basis, params):
    curve, length = daylight(basis, params)
    residual = temp - temp.mean(axis=1, keepdims=True) - HARMONICS @ params[5:]
    # 每天单独拟合 F = 日照曲线 × (截距 + 斜率 × 温度残差)。
    design = np.stack([curve, curve * residual], axis=-1)
    coefficients = (np.linalg.pinv(design) @ ghi[..., None])[..., 0]
    return curve, length, residual, coefficients


def fit_profile(frame):
    ghi = daily(frame, 'nwp_ghi')
    temp = daily(frame, 'nwp_temp')
    basis = season(frame)
    light = ghi > 0
    width = np.linalg.lstsq(basis, light.sum(axis=1), rcond=None)[0]
    center = np.median(light.argmax(axis=1) + (light.sum(axis=1) - 1) / 2)
    cycle = np.linalg.lstsq(HARMONICS, temp.mean(axis=0), rcond=None)[0]
    initial = np.r_[width, center, 1.2, cycle]

    # 取分布在整个训练期的日期估计共同参数，每日的截距和斜率随迭代重新计算。
    indices = np.linspace(0, len(ghi) - 1, min(24, len(ghi)), dtype=int)

    def error(params):
        shape, _, diff, coef = decompose(ghi[indices], temp[indices], basis[indices], params)
        fitted = shape * (coef[:, :1] + coef[:, 1:] * diff)
        return (fitted - ghi[indices]).ravel()

    return least_squares(error, initial, max_nfev=60).x


def reference_curve(curve, length):
    # 训练期观察到白昼约 40 至 56 个采样点，参考峰值约 635 至 955 W/m²。
    return curve * (20 * length - 165)


def log_ratio(values, low, high):
    fraction = np.clip((values - low) / (high - low), 0.001, 0.999)
    return np.log(fraction / (1 - fraction))


def weather_signals(frame, params):
    ghi = daily(frame, 'nwp_ghi')
    temp = daily(frame, 'nwp_temp')
    curve, length, anomaly, coef = decompose(ghi, temp, season(frame), params)
    reference = reference_curve(curve, length)
    # 两个拟合系数的比值加温度残差，等于去除日照外形和每日幅度后的预报信号。
    # 训练期观测范围约为 0.58 到 3.56，向两端略作扩展后进行对数几率变换。
    offset = np.divide(coef[:, :1], coef[:, 1:], out=np.full_like(length, 2.0),
                       where=coef[:, 1:] > 1e-6)
    signal = log_ratio(offset + anomaly, 0.57, 3.57)
    level = signal.mean(axis=1)
    change = np.diff(signal, axis=1).std(axis=1)
    # 用日照长度近似季节均温，保留同季节内的偏冷和偏热信息。
    temp_dev = temp.mean(axis=1) - (14 + 1.55 * (length[:, 0] - 48))
    summary = np.column_stack([level, np.log(np.maximum(change, 1e-6)), temp_dev])
    return signal, reference, summary


def observed_state(frame, reference):
    # 日出、日落附近的分母过小，只用 08:00 至 15:45 的光照变化划分状态。
    measured = daily(frame, 'lmd_ghi')
    ratio = measured / np.maximum(reference, 1.0)
    transformed = log_ratio(ratio, 0.14, 1.005)
    volatility = np.diff(transformed[:, 32:64], axis=1).std(axis=1)
    strength = measured.sum(axis=1) / reference.sum(axis=1)
    # 0 为弱光，1 为波动较大，2 为稳定强光。阈值来自训练期的分布。
    state = np.where(volatility > 0.52, 1, np.where(strength > 0.65, 2, 0))
    return state, transformed


class Expert(NamedTuple):
    center: np.ndarray
    precision: np.ndarray
    log_det: float
    average: float
    coef: np.ndarray
    noise: float
    anchor_weight: float


def regression_features(signal):
    # 用日均值描述整体水平，分开估计日内偏差与两端的变化。
    mean = signal.mean(axis=1, keepdims=True)
    offset = signal - mean
    return np.stack(np.broadcast_arrays(
        np.ones_like(mean), mean, offset, offset[:, :1], offset[:, -1:],
        signal.std(axis=1, keepdims=True)
    ), axis=-1)


def fit_expert(signal, summary, measured, mask):
    # 协方差矩阵的非对角元减半，减小某些状态下样本较少带来的估计波动。
    cov = np.cov(summary.T)
    cov = (cov + np.diag(np.diag(cov))) / 2 + np.eye(3) * 1e-8
    design = regression_features(signal)[mask]
    target = measured[mask]
    coef = np.linalg.lstsq(design, target, rcond=None)[0]
    noise = np.std(target - design @ coef)
    # 光照越平稳，越倾向于本状态的典型水平。
    ratios = 0.14 + 0.865 * expit(measured[:, 32:64])
    spread = np.median(ratios.std(axis=1))
    weight = 0.025 / (0.025 + spread)
    return Expert(summary.mean(axis=0), np.linalg.inv(cov), np.linalg.slogdet(cov)[1],
                  target.mean(), coef, max(noise, 0.01), weight)


def fit_variant(train, mode):
    """各版本使用同一数据接口，树模型用于和前一版对照。"""
    if mode in ('basic', 'weather', 'tree'):
        import 梯度提升树
        return mode, 梯度提升树.fit_variant(train, 'full' if mode == 'tree' else mode)
    if mode not in ('full', 'anchor', 'regression', 'no_history'):
        raise ValueError('未知的预测方法')

    profiles, efficiency = {}, {}
    # 每一类转移都加两次伪计数，防止训练期没有出现某种转移。
    counts = np.full((3, 3), 2.0)
    records = []
    for site, part in train.groupby('site'):
        part = part.sort_values('time')
        params = fit_profile(part)
        profiles[site] = params
        signal, reference, summary = weather_signals(part, params)
        state, observed = observed_state(part, reference)
        np.add.at(counts, (state[:-1], state[1:]), 1)
        # 首日缺少前一天的状态，状态训练样本从第二天开始。
        valid = reference > 0.07 * reference.max(axis=1, keepdims=True)
        records.append((state[1:], signal[1:], summary[1:], observed[1:], valid[1:]))

        irradiance = part.lmd_ghi.to_numpy() / 1000
        fraction = (part.power_mw / part.capacity_mw).to_numpy()
        design = np.column_stack([irradiance, irradiance * part.lmd_temp, irradiance ** 2])
        efficiency[site] = np.linalg.lstsq(design, fraction, rcond=None)[0]

    state, signal, summary, observed, valid = [np.concatenate(x) for x in zip(*records)]
    experts = []
    for label in range(3):
        selected = state == label
        if selected.sum() < 3:
            # 短训练期可能缺少某种天气，此时共用训练期的整体分布。
            selected = np.ones_like(selected)
        expert = fit_expert(signal[selected], summary[selected], observed[selected], valid[selected])
        experts.append(expert)
    return mode, (profiles, efficiency, counts, experts)


def fit(train):
    return fit_variant(train, 'full')


def mixture_median(weights, means, scales):
    # 每个时刻单独求混合分布的中位数，它在三个分量中位数之间。
    lower = means.min(axis=0)
    upper = means.max(axis=0)
    for _ in range(20):
        mid = (lower + upper) / 2
        cdf = weights @ ndtr((mid - means) / scales[:, None])
        lower = np.where(cdf < 0.5, mid, lower)
        upper = np.where(cdf < 0.5, upper, mid)
    return (lower + upper) / 2


def predict(models, history, forecast):
    mode, parameters = models
    if mode in ('basic', 'weather', 'tree'):
        import 梯度提升树
        return 梯度提升树.predict(parameters, history, forecast)

    profiles, efficiency, counts, experts = parameters
    site = forecast.site.iloc[0]
    params = profiles[site]
    history = history.sort_values('time')
    order = np.argsort(forecast.time.to_numpy())
    future = forecast.iloc[order]

    # 由前一天的观测确定转移矩阵的起始行，用次日预报更新状态概率。
    if mode == 'no_history':
        prior = counts.sum(axis=0)
    else:
        yesterday = history.iloc[-96:]
        curve, length = daylight(season(yesterday), params)
        states, _ = observed_state(yesterday, reference_curve(curve, length))
        prior = counts[states[0]]
    signal, reference, summary = weather_signals(future, params)
    features = regression_features(signal)[0]
    log_prob, means, scales = [], [], []
    for j, expert in enumerate(experts):
        diff = summary[0] - expert.center
        distance = diff @ expert.precision @ diff
        # 各类共用相同的归一化常数，softmax 会消去先验的行和及高斯常数项。
        log_prob.append(np.log(prior[j]) - 0.5 * (distance + expert.log_det))
        weight = expert.anchor_weight
        if mode == 'anchor':
            weight = 1
        elif mode == 'regression':
            weight = 0
        estimate = weight * expert.average + (1 - weight) * (features @ expert.coef)
        means.append(estimate)
        scales.append(expert.noise)

    median = mixture_median(softmax(log_prob), np.array(means), np.array(scales))
    ratio = 0.14 + 0.865 * expit(median)
    ghi = np.where(future.nwp_ghi.to_numpy() > 0, reference[0] * ratio / 1000, 0)
    a, b, c = efficiency[site]
    fraction = ghi * (a + b * future.nwp_temp.to_numpy() + c * ghi)
    power = np.clip(fraction, 0, 1) * future.capacity_mw.to_numpy()
    return power[np.argsort(order)]
