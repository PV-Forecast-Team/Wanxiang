# 第三题　次日光伏功率预测

默认运行 `solution.py` 中的天气状态融合模型。模型根据前一天的观测和次日气象预报估计弱光、波动、强光三种状态的概率，逐时计算混合分布的中位数，再按场站换算发电功率。

## 运行

在第三题目录下执行以下命令，依赖版本见 `requirements.txt`。

```powershell
python -m pip install -r requirements.txt
python run.py
```

课程默认验证包含 3 个场站在 12 月 7、15、23、31 日的 12 个预测样本。天气状态融合模型的本地 nMAE 为 1.1578%。

外部预测执行 `python run.py 输入目录 预测结果.csv`，输入目录应包含 `history.csv` 和 `forecast.csv`。

## 对照实验

执行 `python 滚动自测.py` 可生成四轮验证的 `逐日自测.csv` 和另外 147 个站日的 `补充验证.csv`。其中 `tree` 对应梯度提升树，`regression` 对应分状态回归，`full` 对应状态融合，`no_history` 用总体天气频率代替前一天的状态转移概率。

复现梯度提升树的特征消融实验时，给 `q3.py` 的 `--team-solution` 参数传入 `第三题/梯度提升树.py`。该文件的 `full` 指加入七天历史特征的树模型，12 月验证 nMAE 为 1.5208%。

七天历史的隐马尔可夫模型单独保存在 `七天HMM` 目录中。
