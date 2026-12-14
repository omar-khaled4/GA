"""All experiment charts (matplotlib, saved as PNG)."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# group -> [(config id, label shown in the chart)]
GROUPS: Dict[str, List[Tuple[str, str]]] = {
    "selection": [("base", "Tournament (k=3)"), ("roulette", "Roulette wheel")],
    "crossover": [("single", "Single-point"), ("two", "Two-point"), ("base", "Uniform")],
    "mutation": [("mut0.01", "0.01"), ("base", "0.05"), ("mut0.10", "0.10"),
                 ("decay", "Decay 0.10→0.01")],
    "population": [("pop10", "10"), ("base", "20"), ("pop40", "40")],
    "elitism": [("elite0", "0 (none)"), ("base", "2"), ("elite4", "4")],
    "survivor": [("base", "Generational + elitism (E=2)"), ("mu_plus_lambda", "(μ+λ)")],
    "beta": [("beta0.001", "0.001"), ("base", "0.01"), ("beta0.05", "0.05")],
}
TITLES = {"selection": "Selection strategy", "crossover": "Crossover operator",
          "mutation": "Mutation rate", "population": "Population size",
          "elitism": "Elitism (E)", "survivor": "Survivor selection", "beta": "Penalty weight β"}
DIVERSITY_GROUPS = ("mutation", "elitism", "population", "survivor")
# beta changes the fitness scale, so its fitness curves are NOT comparable (boxplots only)
NO_CONVERGENCE = ("beta",)


def _hist(results, cid, key):
    return np.array([r[key] for r in results[cid]])


def convergence(results: Dict, group: str, out: Path, n_runs: int) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for cid, label in GROUPS[group]:
        for axi, key, t in ((ax[0], "best_hist", "Best fitness"), (ax[1], "avg_hist", "Average fitness")):
            h = _hist(results, cid, key)
            x = np.arange(1, h.shape[1] + 1)
            axi.plot(x, h.mean(0), label=label)
            axi.fill_between(x, h.mean(0) - h.std(0), h.mean(0) + h.std(0), alpha=0.15)
            axi.set_title(f"{t} per generation (mean ± std, {n_runs} runs)")
            axi.set_xlabel("Generation"); axi.set_ylabel("Fitness")
    ax[0].legend(title=TITLES[group]); fig.tight_layout()
    fig.savefig(out / f"convergence_{group}.png", dpi=200); plt.close(fig)


def boxplots(results: Dict, group: str, out: Path, baseline: Dict) -> None:
    import pandas as pd  # noqa: F401  (kept local to keep import time low)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
    cols = [("test_acc", "Test accuracy"), ("k", "Selected features (k)"),
            ("reduction_pct", "Feature reduction (%)")]
    labels = [lab for _, lab in GROUPS[group]]
    for axi, (col, title) in zip(ax, cols):
        axi.boxplot([[r[col] for r in results[cid]] for cid, _ in GROUPS[group]], tick_labels=labels)
        axi.set_title(title); axi.set_xlabel(TITLES[group]); axi.set_ylabel(title)
        axi.tick_params(axis="x", rotation=15)
    ax[0].axhline(baseline["test_acc"], ls="--", c="red", label="Baseline (all 30 features)")
    ax[0].legend(loc="lower right")
    fig.tight_layout(); fig.savefig(out / f"boxplots_{group}.png", dpi=200); plt.close(fig)


def diversity(results: Dict, group: str, out: Path) -> None:
    plt.figure(figsize=(7, 4.5))
    for cid, label in GROUPS[group]:
        h = _hist(results, cid, "div_hist")
        plt.plot(np.arange(1, h.shape[1] + 1), h.mean(0), label=label)
    plt.title(f"Population diversity vs generation (by {TITLES[group].lower()})")
    plt.xlabel("Generation"); plt.ylabel("Mean gene std-dev (0 = identical)")
    plt.legend(title=TITLES[group]); plt.tight_layout()
    plt.savefig(out / f"diversity_{group}.png", dpi=200); plt.close()


def feature_frequency(results: Dict, out: Path) -> None:
    runs = [r for lst in results.values() for r in lst]
    cnt = Counter(f for r in runs for f in r["features"])
    items = sorted(cnt.items(), key=lambda kv: kv[1])
    plt.figure(figsize=(9, 9))
    plt.barh([k for k, _ in items], [100 * v / len(runs) for _, v in items])
    plt.title(f"How often each feature was selected ({len(runs)} GA runs)")
    plt.xlabel("% of runs in which the feature was selected"); plt.tight_layout()
    plt.savefig(out / "feature_frequency.png", dpi=200); plt.close()


def make_all(results: Dict, out: Path, baseline: Dict, n_runs: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for g, members in GROUPS.items():
        if not all(cid in results for cid, _ in members):
            continue  # that experiment group has not been run
        if g not in NO_CONVERGENCE:
            convergence(results, g, out, n_runs)
        boxplots(results, g, out, baseline)
        if g in DIVERSITY_GROUPS:
            diversity(results, g, out)
    feature_frequency(results, out)
