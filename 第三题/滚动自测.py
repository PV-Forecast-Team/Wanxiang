"""按时间扩展训练集，比较各模型在同一场站、同一预测日的误差。"""
import numpy as np
import pandas as pd

import solution
from run import load


def evaluate(data, start, offsets, include_tree_variants=True):
    train = data[data.time < start]
    # 三个消融版本共用已经拟合的状态参数，每次只改变预测时使用的信息。
    _, parameters = solution.fit(train)
    models = {mode: (mode, parameters) for mode in ('anchor', 'regression', 'no_history', 'full')}
    for mode in (('basic', 'weather', 'tree') if include_tree_variants else ('tree',)):
        models[mode] = solution.fit_variant(train, mode)

    results = []
    for site, group in data.groupby('site'):
        part = train[train.site == site]
        x = part.nwp_ghi.to_numpy() / 1000
        y = (part.power_mw / part.capacity_mw).to_numpy()
        coef = (x @ y) / (x @ x + 1.0)

        for offset in offsets:
            begin = start + pd.Timedelta(days=offset)
            window = group[(group.time >= begin) & (group.time < begin + pd.Timedelta(days=8))]
            history = window.iloc[:-96]
            truth = window.iloc[-96:]
            forecast = truth.iloc[:, :5]
            capacity = forecast.capacity_mw.to_numpy()
            predictions = {
                '昨日同刻': history.power_mw.to_numpy()[-96:],
                '原版岭回归': np.clip(coef * forecast.nwp_ghi.to_numpy() / 1000, 0, 1) * capacity
            }
            for mode, model in models.items():
                predictions[mode] = solution.predict(model, history, forecast)
            row = {'窗口起点': start.date(), '场站': site, '预测日': truth.time.iloc[0].date()}
            for name, pred in predictions.items():
                error = np.abs(pred - truth.power_mw.to_numpy()) / capacity
                row[name] = error.mean() * 100
            results.append(row)
    return results


def compare(rows, baseline):
    # 每个站日都用同一对模型相减，正数表示融合版误差下降。
    gain = rows[baseline] - rows['full']
    print(f"相对 {baseline}，{int((gain > 0).sum())}/{len(rows)} 个站日改善，"
          f"平均降幅 {gain.mean():+.4f} 个百分点")
    for label, index in [('改善最大', gain.idxmax()), ('退步最大', gain.idxmin())]:
        row = rows.loc[index]
        print(f"{label}：{row['场站']} 站 {row['预测日']}，"
              f"{row[baseline]:.4f}% → {row['full']:.4f}%")


if __name__ == '__main__':
    data = load('train.csv').sort_values(['site', 'time'])
    first_day = data.time.min()
    rows = []
    for offset, blocks in [(141, 8), (205, 8), (269, 8), (333, 4)]:
        start = first_day + pd.Timedelta(days=offset)
        rows.extend(evaluate(data, start, range(0, 8 * blocks, 8)))
    table = pd.DataFrame(rows)
    table.to_csv('逐日自测.csv', index=False, encoding='utf-8-sig', float_format='%.8f', lineterminator='\n')
    print('各窗口平均 nMAE（%）')
    print(table.groupby('窗口起点').mean(numeric_only=True).round(4).to_string())
    last = table['窗口起点'] == table['窗口起点'].max()
    print('前三轮滚动验证')
    compare(table[~last], 'tree')
    print('课程默认验证')
    compare(table[last], 'tree')

    # 固定 9 月 27 日之前的训练集，补测第三轮其余起报日。历史窗口有重叠，单独汇总。
    offsets = [day for day in range(57) if day % 8 != 0]
    extra = pd.DataFrame(evaluate(data, first_day + pd.Timedelta(days=269), offsets, False))
    extra.to_csv('补充验证.csv', index=False, encoding='utf-8-sig', float_format='%.8f', lineterminator='\n')
    print('补充日期平均 nMAE（%）')
    print(extra.mean(numeric_only=True).round(4).to_string())
    compare(extra, 'regression')
