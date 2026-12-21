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
            if not block.time.diff().iloc[1:].eq(pd.Timedelta(minutes=15)).all():
                raise ValueError(f"Time gap in case {site} / {block.time.iloc[0]}")
            yield site, block.iloc[:672], block.iloc[672:]


def history_bias(models, history, forecast, base):
    """Preliminary ablation: add one fixed residual correction to the course ridge."""
    daytime = history.nwp_ghi.to_numpy() >= 100
    if not daytime.any():
        return base
    fitted_history = models[forecast.site.iloc[0]] * history.nwp_ghi.to_numpy() / 1000
    observed_ratio = history.power_mw.to_numpy() / history.capacity_mw.to_numpy()
    bias = np.median((observed_ratio - np.clip(fitted_history, 0, 1))[daytime])
    capacity = forecast.capacity_mw.to_numpy()
    return np.clip(base + bias * capacity * (forecast.nwp_ghi.to_numpy() >= 100),
                   0, capacity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", type=Path,
                        default=Path(__file__).with_name("Q3"))
    parser.add_argument("--variant", action="append", nargs=2, default=[],
                        metavar=("NAME", "SOLUTION_PY"))
    parser.add_argument("--out", type=Path, default=Path("q3_results"))
    args = parser.parse_args()
    frame = pd.read_csv(args.student / "train.csv", parse_dates=["time"])
    frame = frame.sort_values(["site", "time"])
    baseline = load_module(args.student / "solution.py", "course_ridge")
    variants = {name: load_module(Path(path), f"q3_variant_{i}")
                for i, (name, path) in enumerate(args.variant)}
    forecast_cols = ["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]
    folds = {"official_dec": ("2025-11-30", "2026-01-01"),
             "rolling_apr": ("2025-04-01", "2025-05-03"),
             "rolling_jul": ("2025-07-01", "2025-08-02"),
             "rolling_oct": ("2025-10-01", "2025-11-02")}
    rows = []
    for fold, (start, end) in folds.items():
        train = frame[frame.time < start]
        ridge = baseline.fit(train.copy())
        models = {name: model.fit(train.copy()) for name, model in variants.items()}
        for site, history, truth in sample_cases(frame, start, end):
            forecast = truth[forecast_cols]
            course = baseline.predict(ridge, history, forecast)
            predictions = {"SeasonalNaive": history.power_mw.to_numpy()[-96:],
                           "CourseRidge": course,
                           "RidgePlusHistoryBias": history_bias(ridge, history, forecast, course)}
            for name, model in variants.items():
                if name in predictions:
                    raise ValueError(f"Variant name conflicts with baseline: {name}")
                predictions[name] = model.predict(models[name], history.copy(), forecast.copy())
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
    print(means.round(4).to_string())


if __name__ == "__main__":
    main()
