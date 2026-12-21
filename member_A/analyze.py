from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import os, sys

student = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
os.chdir(Path(__file__).resolve().parent)
for directory in ["results", "figures"]:
    Path(directory).mkdir(exist_ok=True)
for font in ["Noto Sans CJK JP", "Microsoft YaHei", "SimHei", "PingFang SC"]:
    if font in font_manager.get_font_names():
        plt.rcParams["font.family"] = font
        break
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
        "font.size": 11,
        "axes.prop_cycle": plt.cycler(
            color=["#142e52", "#d87020", "#00877e", "#8652aa"]
        ),
    }
)


def save(d, name):
    d.to_csv("results/" + name + ".csv", index=False, encoding="utf-8-sig")


def plot(name):
    for ax in plt.gcf().axes:
        ax.grid(axis="y", alpha=0.18)
    plt.tight_layout()
    plt.savefig("figures/" + name + ".png", dpi=185)
    plt.close()


# 学生数据仅在本地读取，历史量先移位再滚动计算。
if student is not None:
    s = pd.read_csv(student / "train.csv", parse_dates=["time"]).sort_values(
        ["site", "time"]
    )
    assert len(s) == 105120 and s.isna().sum().sum() == 0
    assert s.groupby("site").time.diff().dropna().eq(pd.Timedelta("15min")).all()
    s["slot"] = s.time.dt.hour * 4 + s.time.dt.minute // 15
    s["p"] = s.power_mw / s.capacity_mw * 100
    s["lag1"] = s.groupby("site").p.shift(96)
    s["avg7"] = s.groupby(["site", "slot"]).p.transform(
        lambda a: a.shift().rolling(7).mean()
    )
    s["bias7"] = (
        (s.lmd_ghi - s.nwp_ghi)
        .groupby([s.site, s.slot])
        .transform(lambda a: a.shift().rolling(7).mean())
    )
    train = s[s.time < "2025-11-30"]
    rows = []
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    for site, f in train.groupby("site"):
        g = f.dropna()
        light = g[g.nwp_ghi > 50]
        rows.append(
            dict(
                site=site,
                n=len(f),
                capacity=f.capacity_mw.iloc[0],
                peak=f.power_mw.max(),
                mean=f.power_mw.mean(),
                zero=(f.power_mw == 0).mean(),
                **{
                    k: light.p.corr(light[k])
                    for k in ["nwp_ghi", "nwp_temp", "lag1", "avg7", "lmd_ghi"]
                },
                bias_corr=light.bias7.corr(light.lmd_ghi - light.nwp_ghi),
            )
        )
        axs[0].plot(np.arange(96) / 4, f.groupby("slot").p.mean(), label=site, lw=2)
        axs[1].hist(f.p, bins=np.arange(0, 106, 5), histtype="step", lw=2, label=site)
    for ax in axs:
        ax.legend(frameon=False)
    axs[0].set(
        xlabel="本地时刻（小时）", ylabel="平均功率占容量（%）", xticks=range(0, 25, 4)
    )
    axs[1].set(xlabel="功率占容量（%）", ylabel="记录数（对数刻度）", yscale="log")
    plot("sites")
    save(pd.DataFrame(rows), "features")
    save(
        train.groupby(["site", "slot"])
        .agg(
            mean_pct=("p", "mean"),
            mean_mw=("power_mw", "mean"),
            p10=("p", lambda x: x.quantile(0.1)),
            p90=("p", lambda x: x.quantile(0.9)),
        )
        .reset_index(),
        "profiles",
    )
    print(pd.DataFrame(rows).round(4).to_string(index=False))

# 同一起报点的三组预测必须覆盖相同的 96 个时间点。
models = ["SeasonalNaive", "AutoRidge", "AutoLinearRegression"]


def read(folder):
    a = pd.read_csv(
        "outputs/" + folder + "/test_comparison_forecasts.csv",
        parse_dates=["ds", "origin"],
    )
    return (
        a[a.model.isin(models)]
        .pivot(index=["origin", "ds", "y"], columns="model", values="y_pred")
        .reset_index()
    )


d = read("three")
pd.testing.assert_frame_equal(read("pvod_models"), d.drop(columns=models[-1]))
assert d.groupby("origin").size().eq(96).all() and len(d) == 3072
x = (
    pd.read_csv(
        "../packages/energy-expert/dataset/PVOD/station00.csv",
        parse_dates=["date_time"],
    )
    .drop_duplicates("date_time")
    .set_index("date_time")
)
d = d.join(
    x[["nwp_globalirrad", "nwp_directirrad", "lmd_totalirrad", "lmd_temperature"]],
    on="ds",
)
g = d.groupby("origin")
w = g[["nwp_directirrad", "nwp_globalirrad", "lmd_totalirrad"]].sum()
w["ratio"] = w.nwp_directirrad / w.nwp_globalirrad
w["scene"] = np.where(w.ratio >= 0.85, "直射占比较高", "直射占比较低")
for m in models:
    w[m] = (d[m] - d.y).abs().groupby(d.origin).mean()
d = d.join(w[["scene", "ratio"]], on="origin")
save(w.reset_index(), "windows")
save(d, "aligned")
rows = []
for name, f in d.groupby("scene"):
    for m in models:
        e = f[m] - f.y
        rows.append(
            [name, len(f) // 96, m, e.abs().mean(), np.sqrt((e**2).mean()), e.mean()]
        )
scores = pd.DataFrame(
    rows, columns=["scene", "windows", "model", "MAE", "RMSE", "bias"]
)
print(scores.round(5))
save(scores, "weather")
val = pd.read_csv("outputs/three/validation_scores.csv")
test = pd.read_csv("outputs/three/test_comparison_scores.csv")
cols = ["model", "mae", "rmse"]
save(
    val[cols]
    .merge(test[cols], on="model", suffixes=("_validation", "_test"))
    .sort_values("mae_validation"),
    "scores",
)
# 按三个模型的平均 MAE 选取误差最大的窗口。
idx = w[models].mean(axis=1).idxmax()
for key, origin in [("comparison", w.index[0]), ("case", idx)]:
    a = g.get_group(origin).reset_index(drop=True)
    print(key, w.loc[origin], a.loc[a.AutoRidge.sub(a.y).abs().idxmax()])
    fig, axes = plt.subplots(
        2 if key == "case" else 1,
        1,
        figsize=(10, 5 if key == "case" else 3.6),
        squeeze=False,
        sharex=True,
    )
    for j, m in enumerate(["y"] + models[: len(axes) + 1]):
        axes[0, 0].plot(
            a[m],
            label="实测功率" if j == 0 else m,
            lw=2 if j == 0 else 1.6,
            ls=["-", "--", "-.", ":"][j],
        )
    axes[0, 0].set_ylabel("功率（原始单位）")
    if key == "case":
        axes[1, 0].plot(a.lmd_totalirrad, label="实测总辐照度")
        axes[1, 0].plot(a.nwp_globalirrad, label="预报总辐照度", ls="--")
        axes[1, 0].set_ylabel("辐照度（W/m²）")
    for ax in axes[:, 0]:
        ax.legend(ncol=2, frameon=False, fontsize=9, loc="upper right")
    tick = [0, 16, 32, 48, 64, 80, 95]
    axes[-1, 0].set_xticks(tick, a.ds.iloc[tick].dt.strftime("%m-%d\n%H:%M"))
    plot(key)
