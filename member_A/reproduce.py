"""Rebuild the original two runs and all analysis using the existing Wanxiang checkout."""

import os, sys, subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
student = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
if student and not all(
    (student / name).is_file() for name in ["train.csv", "run.py", "solution.py"]
):
    raise SystemExit("Expected the extracted student package directory")
os.chdir(root)
workflow = root.parent / "packages" / "energy-expert"
env = dict(
    os.environ,
    PYTHONPATH=str(workflow),
    OPENBLAS_NUM_THREADS="1",
    MPLBACKEND="Agg",
    PYTHONIOENCODING="utf-8",
)
Path("outputs").mkdir(exist_ok=True)
for d in ["figures", "results"]:
    Path(d).mkdir(exist_ok=True)


def run(args, log, cwd=root):
    print("python", *args, flush=True)
    with open(root / "outputs" / log, "w", encoding="utf8") as out:
        subprocess.run(
            [sys.executable, *args],
            env=env,
            cwd=cwd,
            stdout=out,
            stderr=subprocess.STDOUT,
            check=True,
        )


base = [
    str(workflow / "examples/pvod_models_pipeline.py"),
    str(workflow / "dataset/PVOD/station00.csv"),
    "--h",
    "96",
    "--step",
    "96",
    "--context",
    "672",
    "--season-length",
    "96",
    "--num-samples",
    "3",
    "--models",
    "SeasonalNaive",
    "AutoRidge",
]
run(base + ["--top-k", "2", "--plot", "--output", "outputs/pvod_models"], "run.log")
run(
    base + ["AutoLinearRegression", "--top-k", "3", "--output", "outputs/three"],
    "three.log",
)
if student:
    run(["run.py"], "baseline.log", student)
subprocess.run(
    [sys.executable, "analyze.py", *([str(student)] if student else [])], check=True
)
