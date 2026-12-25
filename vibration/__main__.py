"""Run the experiments and write results.md.

python -m vibration
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t

from .experiment import each_recording_alone, new_surface, same_conditions
from .recordings import load_all


def mean_and_margin(values: list[float]) -> tuple[float, float]:
    """Mean and 95 % confidence interval over the runs."""
    margin = t.ppf(0.975, len(values) - 1) * np.std(values, ddof=1) / np.sqrt(len(values))
    return float(np.mean(values)), float(margin)


def table(title: str, runs: list[dict[str, float]]) -> str:
    lines = [f"## {title}", "", "| Case | Accuracy |", "|---|---|"]
    for case in runs[0]:
        mean, margin = mean_and_margin([run[case] for run in runs])
        lines.append(f"| {case} | {mean:.1%} ± {margin * 100:.1f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m vibration", description=__doc__)
    parser.add_argument("--runs", type=int, default=15, help="runs with different seeds")
    parser.add_argument("--output", type=Path, default=Path("results.md"))
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be 2 or more, to compute the margin")

    features = load_all()
    experiments = {
        "Same conditions: no case, on a PC": same_conditions,
        "New surface: no case, on a table": new_surface,
        "Each recording alone in the test": each_recording_alone,
    }
    parts = [f"# Results\n\nMean of {args.runs} runs, with a 95 % confidence interval.\n"]
    # The runs do not depend on each other, so they can go in parallel.
    with ProcessPoolExecutor(initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for title, experiment in experiments.items():
            runs = list(pool.map(partial(experiment, features), range(args.runs)))
            parts.append(table(title, runs))
            print(parts[-1], flush=True)
    args.output.write_text("\n".join(parts), encoding="utf-8")
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
