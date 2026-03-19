from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path


DEFAULT_HEADER = [
    "timestamp",
    "experiment",
    "best_eval_mean_shots",
    "last_eval_mean_shots",
    "elapsed_seconds",
    "status",
    "description",
    "command",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run an autoresearch-style Battleship RL experiment"
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="",
        help="Optional short label appended to the experiment id",
    )
    parser.add_argument(
        "--description",
        type=str,
        default="",
        help="Human-readable description logged to results.tsv",
    )
    parser.add_argument(
        "--results_tsv",
        type=str,
        default="results.tsv",
        help="Path to the tab-separated experiment log, relative to this folder",
    )
    parser.add_argument(
        "--runs_dir",
        type=str,
        default="runs",
        help="Directory where per-experiment outputs are written, relative to this folder",
    )
    parser.add_argument(
        "--max_wall_time_seconds",
        type=float,
        default=900.0,
        help="Wall-clock budget passed through to training.train",
    )
    parser.add_argument(
        "--python",
        type=str,
        default=sys.executable,
        help="Python executable to launch training with",
    )
    parser.add_argument(
        "--best_run_path",
        type=str,
        default="best_run.json",
        help=(
            "Path to the JSON file updated when a run improves the tracked best; "
            "relative to this folder. Pass an empty string to disable best-run writes."
        ),
    )
    args, train_args = parser.parse_known_args()
    if train_args and train_args[0] == "--":
        train_args = train_args[1:]
    return args, train_args


def _resolve_local_path(base_dir: Path, path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return base_dir / path


def _ensure_results_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=DEFAULT_HEADER, delimiter="\t")
        writer.writeheader()


def _read_best_metric(path: Path) -> float | None:
    if not path.exists():
        return None

    best_metric = None
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row.get("status") == "crash":
                continue
            raw_value = (row.get("best_eval_mean_shots") or "").strip()
            if not raw_value:
                continue
            try:
                metric = float(raw_value)
            except ValueError:
                continue
            if best_metric is None or metric < best_metric:
                best_metric = metric
    return best_metric


def _load_summary(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _append_result(path: Path, row: dict[str, str]) -> None:
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=DEFAULT_HEADER, delimiter="\t")
        writer.writerow(row)


def main() -> int:
    args, train_args = parse_args()

    research_dir = Path(__file__).resolve().parent
    rl_dir = research_dir.parent

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    experiment_id = timestamp if not args.tag else f"{timestamp}-{args.tag}"

    runs_dir = _resolve_local_path(research_dir, args.runs_dir)
    results_tsv = _resolve_local_path(research_dir, args.results_tsv)
    exp_dir = runs_dir / experiment_id
    model_dir = exp_dir / "model"
    log_dir = exp_dir / "logs"
    summary_path = exp_dir / "summary.json"
    train_log = exp_dir / "train.log"
    best_run_path = (
        _resolve_local_path(research_dir, args.best_run_path)
        if args.best_run_path.strip()
        else None
    )
    cache_dir = exp_dir / ".cache"
    mplconfig_dir = exp_dir / ".mplconfig"

    exp_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    mplconfig_dir.mkdir(parents=True, exist_ok=True)
    _ensure_results_file(results_tsv)
    previous_best = _read_best_metric(results_tsv)

    command = [
        args.python,
        "-m",
        "training.train",
        *train_args,
        "--model_dir",
        str(model_dir),
        "--log_dir",
        str(log_dir),
        "--summary_path",
        str(summary_path),
        "--experiment_tag",
        experiment_id,
        "--max_wall_time_seconds",
        str(args.max_wall_time_seconds),
    ]

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["XDG_CACHE_HOME"] = str(cache_dir)
    env["MPLCONFIGDIR"] = str(mplconfig_dir)

    with train_log.open("w", encoding="utf-8") as log_file:
        proc = subprocess.run(
            command,
            cwd=rl_dir,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=False,
        )

    summary = _load_summary(summary_path)
    metric = None if summary is None else summary.get("best_eval_mean_shots")
    last_metric = None if summary is None else summary.get("last_eval_mean_shots")
    elapsed_seconds = None if summary is None else summary.get("elapsed_seconds")

    if proc.returncode != 0 or metric is None:
        status = "crash"
    elif previous_best is None or float(metric) < previous_best:
        status = "keep"
    else:
        status = "discard"

    if status == "keep" and summary is not None and best_run_path is not None:
        best_run = {
            "experiment": experiment_id,
            "best_eval_mean_shots": float(metric),
            "elapsed_seconds": elapsed_seconds,
            "best_model_path": summary.get("best_model_path", ""),
            "final_model_path": summary.get("final_model_path", ""),
            "summary_path": str(summary_path),
        }
        best_run_path.parent.mkdir(parents=True, exist_ok=True)
        with best_run_path.open("w", encoding="utf-8") as f:
            json.dump(best_run, f, indent=2, sort_keys=True)
            f.write("\n")

    description = args.description.strip() or " ".join(train_args).strip() or "baseline"
    row = {
        "timestamp": timestamp,
        "experiment": experiment_id,
        "best_eval_mean_shots": "" if metric is None else f"{float(metric):.4f}",
        "last_eval_mean_shots": "" if last_metric is None else f"{float(last_metric):.4f}",
        "elapsed_seconds": "" if elapsed_seconds is None else f"{float(elapsed_seconds):.1f}",
        "status": status,
        "description": description,
        "command": shlex.join(command),
    }
    _append_result(results_tsv, row)

    print(f"experiment={experiment_id}")
    print(f"status={status}")
    print(f"train_log={train_log}")
    print(f"summary_path={summary_path}")
    if metric is not None:
        print(f"best_eval_mean_shots={float(metric):.4f}")
    if elapsed_seconds is not None:
        print(f"elapsed_seconds={float(elapsed_seconds):.1f}")
    if previous_best is not None:
        print(f"previous_best_eval_mean_shots={previous_best:.4f}")
    print(f"results_tsv={results_tsv}")

    return 0 if proc.returncode == 0 and metric is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
