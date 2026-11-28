"""
Anomaly check (week 11) -- are the most unusual people the ones who reoffend? And did the score help?

Run from the project root with:
    python -m experiments.anomaly_check                  # COMPAS (config.yaml)

Part 1, a diagnostic on the development rows (the locked test set is never touched):
the preprocessing of the config is fitted on the development rows (exactly what the Pipeline does
on training rows), then Isolation Forest and LOF score every person, and the reoffending rate of
the top 5% most unusual people is compared with everyone else's. The detectors never see the
target, so this only describes the data; it is not used by the model.

Part 2, reads the scoreboard: the latest untuned run of each anomaly method (`none`,
`isolation_forest`, `lof`, from `python main.py` with `anomaly.method` changed and tuning off),
compared with `none` on the same folds with corrected_paired_test().

Saves results/<dir>/anomaly_check.txt.
"""
import os
import sys

import numpy as np
import pandas as pd

from experiments.imputer_comparison import development_data
from main import load_config
from src.evaluate import corrected_paired_test
from src.preprocessing import AnomalyScore, build_column_transformer

TOP = 0.05          # the share of most unusual people looked at
METHODS = ["isolation_forest", "lof"]


def top_share_rates(score: np.ndarray, y: pd.Series, top: float = TOP) -> dict:
    """Reoffending rate of the `top` share with the highest score, and of everyone else."""
    cut = np.quantile(score, 1 - top)
    is_top = score >= cut
    return {"people in the top": int(is_top.sum()), "reoffend: top": y[is_top].mean(),
            "reoffend: everyone else": y[~is_top].mean()}


def main(config_path: str = "config.yaml"):
    config = load_config(config_path)
    X_dev, y_dev = development_data(config)
    y = y_dev.to_numpy()
    anomaly = config.get("anomaly") or {}

    # part 1: the top 5% by each detector, on the development rows after preprocessing
    Z = build_column_transformer(config["preprocessing"]).fit_transform(X_dev, y_dev)
    rows, scores = [], {}
    for method in METHODS:
        step = AnomalyScore(method=method, n_neighbors=anomaly.get("n_neighbors", 20),
                            random_state=anomaly.get("random_state", 42))
        scores[method] = step.fit_transform(Z)[:, -1]          # the appended column
        rows.append({"method": method, **top_share_rates(scores[method], pd.Series(y))})
    rates = pd.DataFrame(rows)
    both = (scores["isolation_forest"] >= np.quantile(scores["isolation_forest"], 1 - TOP)) & \
           (scores["lof"] >= np.quantile(scores["lof"], 1 - TOP))
    rank_corr = pd.Series(scores["isolation_forest"]).corr(pd.Series(scores["lof"]), method="spearman")

    # what the top 5% look like, against everyone (median of the raw columns)
    numeric = config["preprocessing"]["numeric_features"]
    profile = pd.DataFrame({"everyone": X_dev[numeric].median()})
    for method in METHODS:
        top = scores[method] >= np.quantile(scores[method], 1 - TOP)
        profile[f"top 5% {method}"] = X_dev.loc[top, numeric].median()

    # part 2: the three runs on the scoreboard
    runs = pd.read_csv(config["output"]["scoreboard"], dtype={"run": str})
    folds = [c for c in runs.columns if c.startswith("fold_")]
    untuned = runs[(runs["tuned"] == False) & (runs["model"] == config["model"]["type"])  # noqa: E712
                   & runs.get("anomaly", pd.Series(index=runs.index, dtype=object)).notna()]
    latest = {m: untuned[untuned["anomaly"] == m].iloc[-1] for m in ["none", *METHODS]
              if (untuned["anomaly"] == m).any()}
    ratio = 1 / (config["cv"]["n_splits"] - 1)
    tests = []
    for method, row in latest.items():
        entry = {"anomaly": method, "run": row["run"], "roc_auc": row["mean"], "std": row["std"]}
        if method != "none" and "none" in latest:
            test = corrected_paired_test(row[folds].astype(float), latest["none"][folds].astype(float), ratio)
            entry.update({"diff vs none": test["mean_diff"], "wins": test["wins"], "p_value": test["p_value"]})
        tests.append(entry)
    tests = pd.DataFrame(tests)

    f3 = lambda v: f"{v:.3f}"
    text = (f"Anomaly check: {len(X_dev)} development rows of {config['data']['path']}, after the "
            f"preprocessing of {config_path} (fitted on these rows). Overall reoffending rate: {y.mean():.3f}.\n\n"
            f"Reoffending rate of the top {TOP:.0%} most unusual people, by detector:\n"
            + rates.to_string(index=False, float_format=f3)
            + f"\n\nPeople in both top {TOP:.0%}s: {int(both.sum())}   |   "
              f"rank correlation of the two scores (Spearman): {rank_corr:.2f}\n\n"
            + "Median of each numeric column, everyone vs the top 5%:\n" + profile.to_string(float_format=lambda v: f"{v:.1f}")
            + "\n\nThe three runs (python main.py, tuning off), ROC-AUC, each method against none on the same folds:\n"
            + (tests.to_string(index=False, float_format=lambda v: f"{v:.4f}") if len(tests) else "no runs found")
            + "\n")
    print(text)

    results_dir = config.get("output", {}).get("results_dir", "results")
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, "anomaly_check.txt")
    with open(path, "w") as f:
        f.write(text)
    print(f"Saved to {path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "config.yaml")
