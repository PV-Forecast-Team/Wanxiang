"""Run three upstream PVOD models and compare their shared test windows."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expert", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "实验结果")
    parser.add_argument("--min-train-size", type=int)
    parser.add_argument("--scenes", type=Path, help="Optional CSV with origin,scene")
    args = parser.parse_args()
    sys.path[:0] = [str(args.expert.resolve()), str((args.expert / "examples").resolve())]
    from pvod_split_pipeline import load_station
    from eneygyexpert.data import ForecastData
    from eneygyexpert.pipeline import train_validation_test
    from eneygyexpert.rolling_models import create_model
    from eneygyexpert.rolling_models.report import save_pipeline_result

    names = ["SeasonalNaive", "AutoRidge", "AutoLinearRegression"]
    h = 96
    frame = load_station(args.expert / "dataset/PVOD/station00.csv")
    frame["unique_id"] = "PVOD"
    models = [create_model(names[0], h=h, season_length=h)]
    models += [create_model(n, h=h, season_length=h, context_length=672,
                            num_samples=3) for n in names[1:]]
    result = train_validation_test(ForecastData(frame, "15min"), models, h=h,
                                   step_size=h, seasonality=h, top_k=len(names),
                                   min_train_size=args.min_train_size)
    args.out.mkdir(parents=True, exist_ok=True)
    save_pipeline_result(result, args.out)
    scored = pd.concat([result.test_results[n].forecasts for n in names],
                       ignore_index=True)
    weather = frame[["ds", "nwp_globalirrad", "nwp_directirrad", "lmd_totalirrad"]]
    scored = scored.merge(weather, on="ds", validate="many_to_one")
    threshold = 0.85
    unique = scored.drop_duplicates(["origin", "ds"]).sort_values("ds")
    totals = unique.groupby("origin")[["nwp_directirrad", "nwp_globalirrad"]].sum()
    scenes = (totals.nwp_directirrad / totals.nwp_globalirrad).rename("direct_ratio").reset_index()
    if args.scenes:
        labels = pd.read_csv(args.scenes, parse_dates=["origin"])
        scenes = scenes.merge(labels[["origin", "scene"]], on="origin",
                            how="left", validate="one_to_one")
        if scenes.scene.isna().any():
            raise ValueError("Missing scene labels for test origins")
    else:
        scenes["scene"] = np.where(scenes.direct_ratio >= threshold,
                                   "直射占比较高", "直射占比较低")
    if scenes.scene.nunique() < 2:
        raise ValueError("Need at least two nonempty test scenes")
    scored = scored.merge(scenes, on="origin", validate="many_to_one")
    scored["error"] = scored.y_pred - scored.y
    scores = scored.groupby(["scene", "model"]).agg(
        windows=("origin", "nunique"), points=("ds", "size"),
        mae=("absolute_error", "mean"), mse=("squared_error", "mean"),
        bias=("error", "mean"))
    scores["rmse"] = np.sqrt(scores.pop("mse"))
    scores.to_csv(args.out / "scenario_scores.csv")
    scenes.to_csv(args.out / "test_scenes.csv", index=False)
    window_scores = scored.groupby(["origin", "scene", "model"]).absolute_error.mean()
    window_scores.rename("mae").to_csv(args.out / "window_scores.csv")
    case_origin = scored.groupby("origin").absolute_error.mean().idxmax()
    case = scored[scored.origin == case_origin]
    case.to_csv(args.out / "case.csv", index=False)
    fig, (ax, met) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                  layout="constrained")
    observations = case.drop_duplicates("ds")
    ax.plot(observations.ds, observations.y, label="Observed", color="black")
    for name, group in case.groupby("model"):
        ax.plot(group.ds, group.y_pred, label=name, linewidth=1.4)
    ax.set_ylabel("Power (source scale)")
    ax.legend(ncol=2)
    met.plot(observations.ds, observations.nwp_globalirrad, label="NWP global")
    met.plot(observations.ds, observations.lmd_totalirrad, label="Observed global")
    met.set_ylabel("Irradiance (W/m²)")
    met.set_xlabel("Timestamp")
    met.legend()
    for axis in (ax, met):
        axis.grid(alpha=.2)
    fig.savefig(args.out / "case.png", dpi=170)
    manifest = {"threshold": threshold, "scene_csv": str(args.scenes or ""),
                "case_origin": str(case_origin), "inner_windows": result.inner_n_windows,
                "model_seeds": 0,
                "boundaries": {k: str(v) for k, v in result.boundaries.items()}}
    (args.out / "experiment.json").write_text(json.dumps(manifest, indent=2))
    print(scores.to_string())


if __name__ == "__main__":
    main()
