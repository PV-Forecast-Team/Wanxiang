"""三状态高斯隐马尔可夫模型与次日光伏功率预测。"""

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
    # 初始训练段观测范围约为 0.58 到 3.56，向两端略作扩展后进行对数几率变换。
    offset = np.divide(coef[:, :1], coef[:, 1:], out=np.full_like(length, 2.0),
                       where=coef[:, 1:] > 1e-6)
    signal = log_ratio(offset + anomaly, 0.57, 3.57)
    level = signal.mean(axis=1)
    change = np.diff(signal, axis=1).std(axis=1)
    # 用日照长度近似季节均温，保留同季节内的偏冷和偏热信息。
    temp_dev = temp.mean(axis=1) - (14 + 1.55 * (length[:, 0] - 48))
    summary = np.column_stack([level, np.log(np.maximum(change, 1e-6)), temp_dev])
    return signal, reference, summary


class HMM(NamedTuple):
    prob: np.ndarray
    trans: np.ndarray
    centers: np.ndarray
    cov: np.ndarray


def log_density(obs, centers, cov):
    # 次日只有预报特征，取联合正态分布前几维的边缘分布。
    n = obs.shape[1]
    delta = obs[:, None, :] - centers[:, :n]
    sub = cov[:, :n, :n]
    distance = np.einsum('tki,kij,tkj->tk', delta, np.linalg.inv(sub), delta)
    return -0.5 * (n * np.log(2 * np.pi) + np.linalg.slogdet(sub)[1] + distance)


def smooth(log_b, initial, trans):
    """前向、后向递推。每一步用前向归一化系数缩放，避免长序列连乘下溢。"""
    mx = log_b.max(axis=1)
    b = np.exp(log_b - mx[:, None])
    alpha = np.empty_like(b)
    scale = np.empty(len(b))
    prior = initial
    for t, row in enumerate(b):
        joint = prior * row
        scale[t] = joint.sum()
        alpha[t] = joint / scale[t]
        prior = alpha[t] @ trans

    # beta[t] 是已知第 t 天状态后，后续观测的相对似然。
    beta = np.ones_like(b)
    for t in range(len(b) - 2, -1, -1):
        beta[t] = trans @ (b[t + 1] * beta[t + 1]) / scale[t + 1]
    counts = trans * (alpha[:-1].T @ (b[1:] * beta[1:] / scale[1:, None]))
    return alpha * beta, counts, (mx + np.log(scale)).sum()


def estimate(obs, gamma):
    counts = gamma.sum(axis=0)
    centers = gamma.T @ obs / counts[:, None]
    delta = obs[:, None, :] - centers
    cov = np.einsum('tki,tkj,tk->kij', delta, delta, gamma) / counts[:, None, None]
    cov += np.diag(np.maximum(obs.var(axis=0), 1e-8)) * 1e-6
    return centers, cov


def baum_welch(sequences, steps=40):
    # 用实测波动程度和光照强弱初始化，此后用每一天的后验概率更新全部参数。
    obs = np.concatenate(sequences)
    volatile = obs[:, -1] > np.quantile(obs[:, -1], 2 / 3)
    high = obs[:, -2] > np.median(obs[~volatile, -2])
    labels = np.where(volatile, 1, np.where(high, 2, 0))
    gamma = np.eye(3)[labels]
    trans = np.eye(3) * 0.55 + 0.15
    initial = np.full(3, 1 / 3)
    trace = []
    for _ in range(steps):
        centers, cov = estimate(obs, gamma)
        results = [smooth(log_density(seq, centers, cov), initial, trans) for seq in sequences]
        gamma = np.concatenate([r[0] for r in results])
        counts = sum(r[1] for r in results)
        trace.append(sum(r[2] for r in results))
        if len(trace) > 1 and abs(trace[-1] - trace[-2]) < 1e-5:
            break
        if len(trace) < steps:
            trans = np.maximum(counts, 1e-10)
            trans /= trans.sum(axis=1, keepdims=True)
    # 新片段的首日取训练期状态占比，不假设各个片段都从同一种天气开始。
    return HMM(gamma.mean(axis=0), trans, centers, cov), gamma, trace


def forecast_prob(model, past, future):
    prior = model.prob
    if len(past):
        for log_b in log_density(past, model.centers, model.cov):
            prior = softmax(np.log(prior) + log_b) @ model.trans
    log_b = log_density(future, model.centers, model.cov)[0]
    return softmax(np.log(prior) + log_b)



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


def daily_observations(frame, reference, summary):
    # 只在训练和历史阶段调用。正午附近参考光照较强，除法比日出日落时更稳定。
    ratio = daily(frame, 'lmd_ghi') / np.maximum(reference, 1.0)
    target = log_ratio(ratio, 0.14, 1.005)
    noon = target[:, 32:64]
    change = np.diff(noon, axis=1).std(axis=1)
    obs = np.column_stack([summary, noon.mean(axis=1), np.log(np.maximum(change, 1e-6))])
    return obs, target


def design_matrix(signal):
    # 日平均预报反映全天光照水平，偏差反映当前时刻相对于全天的变化。
    mean = signal.mean(axis=1, keepdims=True)
    return np.stack([np.ones_like(signal), np.broadcast_to(mean, signal.shape),
                     signal - mean], axis=-1)


def weighted_fit(x, y, weight):
    scale = np.sqrt(weight)
    return np.linalg.lstsq(x * scale[:, None], y * scale, rcond=None)[0]


def fit_curves(signal, measured, mask, gamma, robust):
    x = design_matrix(signal)[mask]
    y = measured[mask]
    # 一天内各点沿用当天的平滑概率。夜间和接近日出日落的时刻不参与拟合。
    weight = np.repeat(gamma, mask.sum(axis=1), axis=0)
    coefs, scales = [], []
    for prob in weight.T:
        coef = weighted_fit(x, y, prob)
        sigma = max(np.sqrt(np.average((x @ coef - y) ** 2, weights=prob)), 0.01)
        if robust:
            # 迭代加权最小二乘求 pseudo-Huber 损失的极小值，降低大残差的影响。
            for _ in range(30):
                error = (x @ coef - y) / sigma
                updated = weighted_fit(x, y, prob / np.sqrt(1 + error ** 2))
                change = np.max(np.abs(updated - coef))
                coef = updated
                if change < 1e-9:
                    break
        coefs.append(coef)
        scales.append(sigma)
    return np.stack(coefs), np.array(scales)


class Model(NamedTuple):
    profiles: dict
    efficiency: dict
    hmm: HMM
    coefs: np.ndarray
    scales: np.ndarray
    days: int
    use_measured: bool


def fit_variant(train, days=7, robust=True, use_measured=True):
    """保持天气模型不变，分别考察历史长度和状态内回归方式。"""
    if not 0 <= days <= 7:
        raise ValueError('历史长度应在 0 至 7 天之间')
    profiles, efficiency, sequences, records = {}, {}, [], []
    for site, frame in train.groupby('site'):
        frame = frame.sort_values('time')
        params = fit_profile(frame)
        profiles[site] = params
        signal, reference, summary = weather_signals(frame, params)
        obs, target = daily_observations(frame, reference, summary)
        sequences.append(obs)
        valid = reference > 0.07 * reference.max(axis=1, keepdims=True)
        records.append((signal, target, valid))

        # 以装机容量为尺度，分站拟合辐照度、温度与功率的关系。
        g = frame.lmd_ghi.to_numpy() / 1000
        design = np.column_stack([g, g * frame.lmd_temp.to_numpy(), g ** 2])
        fraction = (frame.power_mw / frame.capacity_mw).to_numpy()
        efficiency[site] = np.linalg.lstsq(design, fraction, rcond=None)[0]

    # 仅合并站内转移的期望计数。不同场站的首尾两天不相邻。
    model, gamma, _ = baum_welch(sequences)
    signal, target, valid = [np.concatenate(items) for items in zip(*records)]
    coefs, scales = fit_curves(signal, target, valid, gamma, robust)
    return Model(profiles, efficiency, model, coefs, scales, days, use_measured)


def fit(train):
    return fit_variant(train)


def predict(models, history, forecast):
    site = forecast.site.iloc[0]
    params = models.profiles[site]
    order = np.argsort(forecast.time.to_numpy())
    future = forecast.iloc[order]
    signal, reference, summary = weather_signals(future, params)
    past = np.empty((0, 5))
    if models.days:
        recent = history.sort_values('time').iloc[-96 * models.days:]
        _, ref, past = weather_signals(recent, params)
        if models.use_measured:
            past, _ = daily_observations(recent, ref, past)
    weights = forecast_prob(models.hmm, past, summary)

    # 96 个时刻共用同一组天气概率，按时刻求混合分布的中位数。
    means = models.coefs @ design_matrix(signal)[0].T
    median = mixture_median(weights, means, models.scales)
    ratio = 0.14 + 0.865 * expit(median)
    ghi = np.where(future.nwp_ghi.to_numpy() > 0, reference[0] * ratio / 1000, 0)
    a, b, c = models.efficiency[site]
    fraction = ghi * (a + b * future.nwp_temp.to_numpy() + c * ghi)
    power = np.clip(fraction, 0, 1) * future.capacity_mw.to_numpy()
    return power[np.argsort(order)]
