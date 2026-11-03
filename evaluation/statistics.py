"""Correlations and binary AUC, with paired 2,000-draw bootstrap intervals."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from bootstrap import evaluate, paired, auc_bootstrap

ROOT = Path(__file__).resolve().parents[1]


def run(case):
    folder = ROOT / "results" / case
    trials = pd.read_csv(folder / "trials.csv", dtype={"speaker": str})
    costs = trials.groupby("item")[["sr_alt_cost", "base_alt_cost"]].first()

    scores = pd.DataFrame(index=costs.index)
    scores["SR:raw"] = 1 / (1 + costs.sr_alt_cost)
    scores["combined:raw"] = 1 / ((1 + costs.sr_alt_cost) * (1 + costs.base_alt_cost))
    scores["SR:log_raw"] = -np.log1p(costs.sr_alt_cost)
    scores["combined:log_raw"] = scores["SR:log_raw"] - np.log1p(costs.base_alt_cost)
    comparisons = [("combined:" + scale, "SR:" + scale) for scale in ["raw", "log_raw"]]

    summary, item_means, draws = evaluate(trials, scores, reps=2000)
    differences = paired(draws, summary, list(scores.columns), comparisons)
    summary.to_csv(folder / "correlations.csv", index=False)
    differences.to_csv(folder / "differences.csv", index=False)

    if case != "english":
        # AUC weights each derived form equally in Russian, each item in Turkish.
        unit = "GenSR" if case.startswith("russian") else "item"
        trial_predictions = scores.reindex(trials.item).reset_index(drop=True)
        auc, auc_differences = auc_bootstrap(
            trials, trial_predictions, comparisons, unit=unit, cluster=unit, reps=2000
        )
        auc.to_csv(folder / "auc.csv", index=False)
        auc_differences.to_csv(folder / "auc_differences.csv", index=False)
    print(case, "statistics saved", flush=True)


if __name__ == "__main__":
    cases = sys.argv[1:]
    if not cases:
        cases = sorted(folder.name for folder in (ROOT / "results").iterdir() if folder.is_dir())
    for case in cases:
        run(case)
