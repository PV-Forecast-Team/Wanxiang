# 光伏功率滚动预测与天气场景分析

基于 Wanxiang 的 energy-expert 示例（065315c）。按时间顺序划分训练、验证和测试段，比例约为 60%、20%、20%。预测长度、步长和季节周期均为 96 点，历史上下文参数为 672，自动搜索 3 组配置，MLForecast 采样种子为 0，示例绘图种子为 42。

## 复现

在仓库根目录的 Python 3.12 虚拟环境中执行以下命令。中文绘图可使用微软雅黑或 Noto Sans CJK。

```bash
python -m pip install -r member_A/requirements.txt
python member_A/reproduce.py
```

默认读取仓库 packages/energy-expert 下的 station00.csv。先运行 SeasonalNaive 和 AutoRidge，再加入 AutoLinearRegression。两次运行均保留所有单模型的测试分数，逐点核对前两个模型的预测是否一致。原始输出和日志保存在本地 member_A/outputs 目录。

如需同时完成第三题的探索性分析和基线自测，将原版学生包放在仓库外，传入含 train.csv、run.py 和 solution.py 的目录。

```powershell
python member_A/reproduce.py "D:\Wanxiang_PV_Student"
```

若已生成两组预测，只需用同样的参数运行 member_A/analyze.py 即可更新图表。

## 验证排名与测试误差

|模型|验证 MAE|测试 MAE|测试 RMSE|
|---|---:|---:|---:|
|AutoRidge|0.4993|0.3504|0.6973|
|SeasonalNaive|0.5082|0.3727|0.7758|
|AutoLinearRegression|0.5264|0.3907|0.7367|

每个模型均评估 32 个完整测试窗口，共 3,072 点。以下为首个窗口。

![首个测试窗口](figures/comparison.png)

## 天气场景与误差

用每个窗口的预报直射辐照度之和除以预报总辐照度之和，以 0.85 为分界。较低组共 7 个窗口，较高组共 25 个。AutoRidge 的 MAE 分别为 0.5436 和 0.2963。该分组用于描述预报条件，不能视为实测天气标签。

三个模型平均 MAE 最大的窗口从 2019 年 6 月 3 日 17:45 开始。次日 06:15 实测总辐照度只有 75 W/m²，预报为 606.31 W/m²。三种模型依赖历史功率，均高估了这一时刻的功率。

![高误差窗口](figures/case.png)

## 模拟场站特征

仅用 2025 年 1 月 1 日至 11 月 29 日计算训练统计。对预报辐照度高于 50 W/m² 且已有七天历史的时刻，三个站的预报辐照度与归一化功率的相关系数均高于前日同期功率。实测辐照度仅作事后对照。原版学生包本地验证的前日基线和岭回归 nMAE 分别为 2.4727% 和 1.8383%。

![三站归一化功率](figures/sites.png)
