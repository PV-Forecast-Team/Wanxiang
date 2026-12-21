"""先预测辐照度预报误差的条件中位数，再分场站换算为光伏功率。"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

POINTS = 96


def days(frame, column):
    return frame[column].to_numpy(dtype=float).reshape(-1, POINTS)


def reference(ghi):
    # 按白昼长度估计日照曲线的位置和宽度，消除季节和时刻的量级差异。
    light = ghi > 0
    length = light.sum(axis=1, keepdims=True)
    start = light.argmax(axis=1, keepdims=True)
    phase = (np.arange(POINTS) - start + 0.5) / np.maximum(length, 1)
    profile = np.sin(np.pi * np.clip(phase, 0, 1)) ** 1.2
    # 按训练期冬夏峰值取近似线性尺度，日出、日落附近设下限以免分母过小。
    return np.maximum(profile * (20 * length - 160), 25)


def previous(values, lag):
    shifted = np.zeros_like(values)
    shifted[lag:] = values[:-lag]
    return shifted


def features(ghi, temp, observed, cycle, mode):
    ref = reference(ghi)
    daylight = ghi > 0
    total = ref.sum(axis=1, keepdims=True)
    strength = ghi.sum(axis=1, keepdims=True) / total
    ratio = ghi / ref
    deviation = ratio - strength
    columns = [ratio, strength, deviation, ref, ghi, temp,
               np.std(deviation * daylight, axis=1, keepdims=True)]
    curvature = np.diff(ghi, n=2, axis=1).std(axis=1, keepdims=True)
    columns.extend([curvature / total, curvature / np.maximum(ghi.sum(axis=1, keepdims=True), 1)])
    if mode != 'basic':
        # 先去掉各日均温和训练期典型日周期，剩余波动反映预报曲线的局部变化。
        anomaly = temp - temp.mean(axis=1, keepdims=True) - cycle
        columns.extend([anomaly, anomaly.std(axis=1, keepdims=True),
                        np.diff(anomaly, axis=1).std(axis=1, keepdims=True)])
    if mode == 'full':
        # 所有实测量先向后错一天。预测日的实测值不参与任何特征。
        actual = observed.sum(axis=1, keepdims=True) / total
        yesterday = previous(actual, 1)
        recent = sum(previous(actual, lag) for lag in range(1, 8)) / 7
        mean_temp = temp.mean(axis=1, keepdims=True)
        past_temp = sum(previous(mean_temp, lag) for lag in range(1, 8)) / 7
        columns.extend([mean_temp - past_temp, yesterday, yesterday - strength, recent,
                        yesterday - previous(strength, 1)])
    return np.stack(np.broadcast_arrays(*columns), axis=-1), ref


def fit_variant(train, mode):
    """basic 仅用当天基础特征，weather 增加温度波动，full 再加入历史信息。"""
    if mode not in ('basic', 'weather', 'full'):
        raise ValueError('未知的特征组合')
    train = train.sort_values(['site', 'time'])
    temp = days(train, 'nwp_temp')
    cycle = np.median(temp - temp.mean(axis=1, keepdims=True), axis=0)
    samples, targets, weights = [], [], []
    efficiency = {}
    for site, part in train.groupby('site'):
        ghi = days(part, 'nwp_ghi')
        x, ref = features(ghi, days(part, 'nwp_temp'), days(part, 'lmd_ghi'), cycle, mode)
        power = days(part, 'power_mw') / days(part, 'capacity_mw')
        measured = days(part, 'lmd_ghi') / 1000
        # 以装机容量归一化，分站估计温度和强光对转换效率的影响。
        design = np.stack([measured, measured * days(part, 'lmd_temp'), measured ** 2], axis=-1)
        efficiency[site] = np.linalg.lstsq(
            design.reshape(-1, 3), power.ravel(), rcond=None
        )[0]
        mask = ghi > 0
        mask[:7] = False
        # 目标是相对辐照度基线的修正量，按参考辐照度加权后对应辐照度的绝对误差。
        samples.append(x[mask])
        targets.append(((1000 * measured - ghi) / ref)[mask])
        weights.append(ref[mask] / 1000)
    model = HistGradientBoostingRegressor(
        loss='absolute_error', max_leaf_nodes=12, min_samples_leaf=80,
        max_iter=100, learning_rate=0.07, early_stopping=False, random_state=42)
    with threadpool_limits(limits=1):
        model.fit(np.vstack(samples), np.concatenate(targets), sample_weight=np.concatenate(weights))
    return model, cycle, mode, efficiency


def fit(train):
    return fit_variant(train, 'full')


def predict(models, history, forecast):
    model, cycle, mode, efficiency = models
    history = history.sort_values('time')
    order = np.argsort(forecast['time'].to_numpy())
    future = forecast.iloc[order]
    ghi = np.vstack([days(history, 'nwp_ghi'), days(future, 'nwp_ghi')])
    temp = np.vstack([days(history, 'nwp_temp'), days(future, 'nwp_temp')])
    observed = np.vstack([days(history, 'lmd_ghi'), np.zeros(POINTS)])
    x, ref = features(ghi, temp, observed, cycle, mode)
    with threadpool_limits(limits=1):
        correction = model.predict(x[-1])
    corrected = np.maximum(ghi[-1] + ref[-1] * correction, 0)
    irradiance = np.where(ghi[-1] > 0, corrected / 1000, 0)
    a, b, c = efficiency[future.site.iloc[0]]
    fraction = irradiance * (a + b * temp[-1] + c * irradiance)
    power = np.clip(fraction, 0, 1) * future['capacity_mw'].to_numpy()
    return power[np.argsort(order)]
