# 七天历史观测下的隐马尔可夫模型预测

在 Windows、Python 3.13.13 环境下验证。依赖版本见 requirements.txt。进入本目录，复制第三题目录中的训练数据后运行

```powershell
Copy-Item ../../train.csv ./train.csv
python -m pip install -r requirements.txt
python -B run.py
```

默认验证用 2025 年 1 月 1 日至 11 月 29 日的观测训练，预测 12 月 7、15、23、31 日。三个场站的平均 nMAE 为 1.2294%。模型训练和预测没有随机抽样。

外部输入目录应包含按 case_id 标记的 history.csv 和 forecast.csv。每个样本提供同一场站过去七天的 672 行记录与次日 96 行预报。以下命令使用完整训练表拟合一次，分别输出各样本的 96 个功率值，单位为 MW。

```powershell
python -B run.py 输入目录 预测结果.csv
```


