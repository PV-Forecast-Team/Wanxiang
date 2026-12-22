"""Evaluate Q3 baselines and interchangeable ablation modules on identical cases."""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load_module(path, name):
    sys.path.insert(0, str(path.resolve().parent))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def sample_cases(frame, cutoff, end):
    for site, series in frame[(frame.time >= cutoff) & (frame.time < end)].groupby("site"):
        for start in range(0, len(series) - 768 + 1, 768):
            block = series.iloc[start:start + 768]
            times = block.time.to_numpy(dtype="datetime64[ns]")
            if not np.all(np.diff(times) == np.timedelta64(15, "m")):
                raise ValueError(f"Time gap in case {site} / {block.time.iloc[0]}")
            yield site, block.iloc[:672], block.iloc[672:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", type=Path,
                        default=Path(__file__).with_name("Q3"))
    parser.add_argument("--team-solution", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "实验结果")
    args = parser.parse_args()
    frame = pd.read_csv(args.student / "train.csv", parse_dates=["time"])
    frame = frame.sort_values(["site", "time"])
    baseline = load_module(args.student / "solution.py", "course_ridge")
    team = load_module(args.team_solution, "team_solution")
    forecast_cols = ["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]
    folds = {"rolling_may": ("2025-05-22", "2025-07-25"),
             "rolling_jul": ("2025-07-25", "2025-09-27"),
             "rolling_sep": ("2025-09-27", "2025-11-30"),
             "official_dec": ("2025-11-30", "2026-01-01")}
    rows = []
    for fold, (start, end) in folds.items():
        train = frame[frame.time < start]
        ridge = baseline.fit(train.copy())
        models = {mode: team.fit_variant(train.copy(), mode) for mode in ("basic", "weather")}
        models["full"] = team.fit(train.copy())
        for site, history, truth in sample_cases(frame, start, end):
            forecast = truth[forecast_cols]
            course = baseline.predict(ridge, history, forecast)
            predictions = {"SeasonalNaive": history.power_mw.to_numpy()[-96:],
                           "CourseRidge": course}
            for mode, model in models.items():
                predictions[mode] = team.predict(model, history.copy(), forecast.copy())
            for name, pred in predictions.items():
                pred = np.asarray(pred, dtype=float)
                if pred.shape != (96,) or not np.isfinite(pred).all():
                    raise ValueError(f"{name} must predict 96 finite values")
                error = np.abs(pred - truth.power_mw.to_numpy()) / truth.capacity_mw.to_numpy()
                rows.append((fold, site, truth.time.iloc[0], name, error.mean() * 100))
    cases = pd.DataFrame(rows, columns=["fold", "site", "date", "model", "nmae_pct"])
    site_scores = cases.groupby(["fold", "model", "site"]).nmae_pct.mean()
    means = site_scores.groupby(["fold", "model"]).mean().unstack()
    args.out.mkdir(parents=True, exist_ok=True)
    cases.to_csv(args.out / "case_scores.csv", index=False)
    site_scores.to_csv(args.out / "site_scores.csv")
    means.to_csv(args.out / "fold_scores.csv")
    paired = cases.pivot(index=["fold", "site", "date"], columns="model", values="nmae_pct")
    paired["history_gain_pp"] = paired.weather - paired.full
    paired.to_csv(args.out / "paired_scores.csv")
    summary = paired.groupby(level="fold").history_gain_pp.agg(
        cases="size", wins=lambda x: x.gt(0).sum(), mean_gain_pp="mean", median_gain_pp="median")
    summary.to_csv(args.out / "ablation_summary.csv")
    print(means.round(4).to_string())


if __name__ == "__main__":
    main()
