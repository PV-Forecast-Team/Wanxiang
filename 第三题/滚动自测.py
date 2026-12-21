"""在公开训练集上按日期推进，比较三个特征组合。"""
import numpy as np
import pandas as pd

import solution
from run import load


def evaluate(data, start, blocks):
    train = data[data.time < start]
    models = {mode: solution.fit_variant(train, mode) for mode in ('basic', 'weather', 'full')}
    results = []
    for site, group in data.groupby('site'):
        # 与学生包原始岭回归相同，每个场站分别拟合一个无截距系数。
        part = train[train.site == site]
        x = part.nwp_ghi.to_numpy() / 1000
        y = (part.power_mw / part.capacity_mw).to_numpy()
        coef = (x @ y) / (x @ x + 1.0)

        # 每八天为一组，前七天提供历史，最后一天的实测功率只参与评分。
        for block in range(blocks):
            begin = start + pd.Timedelta(days=8 * block)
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


def compare_history(rows):
    # 同一场站、同一天配对，正值表示加入历史信息后误差减小。
    gain = rows['weather'] - rows['full']
    print(f"历史特征使 {int((gain > 0).sum())}/{len(rows)} 个站日的误差下降")
    print(f"平均降幅 {gain.mean():+.4f} 个百分点，中位数 {gain.median():+.4f} 个百分点")
    for label, index in [('改善最大', gain.idxmax()), ('退步最大', gain.idxmin())]:
        row = rows.loc[index]
        print(f"{label}：{row['场站']} 站 {row['预测日']}，"
              f"{row['weather']:.4f}% → {row['full']:.4f}%")


if __name__ == '__main__':
    data = load('train.csv').sort_values(['site', 'time'])
    rows = []
    for offset, blocks in [(141, 8), (205, 8), (269, 8), (333, 4)]:
        start = data.time.min() + pd.Timedelta(days=offset)
        rows.extend(evaluate(data, start, blocks))
    table = pd.DataFrame(rows)
    table.to_csv('逐日自测.csv', index=False, encoding='utf-8-sig', float_format='%.8f')
    print('各窗口平均 nMAE（%）')
    print(table.groupby('窗口起点').mean(numeric_only=True).round(4).to_string())
    last_window = table['窗口起点'] == table['窗口起点'].max()
    print('前三轮滚动验证')
    compare_history(table[~last_window])
    print('课程默认验证')
    compare_history(table[last_window])
