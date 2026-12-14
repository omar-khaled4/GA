"""Run the full experiment suite (one factor changed at a time) and save CSV/JSON + plots.

Base configuration: tournament (k=3) + uniform crossover + mutation 0.05.
Each other configuration changes exactly ONE thing, so any difference is caused by that change.

Usage (from the repo root):
    python src/run_experiments.py --runs 15 --generations 25 --pop 20
Results are cached per configuration (outputs/raw_*.pkl), so you can stop and resume.
"""
from __future__ import annotations

import argparse
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from ga import GAParams, baseline_metrics, run_many
from plots import make_all
from source_code import get_prepared_data

ROOT = Path(__file__).resolve().parent.parent


def build_configs(base: GAParams) -> dict:
    return {
        "base": base,
        "roulette": replace(base, selection="roulette"),
        "single": replace(base, crossover="single"),
        "two": replace(base, crossover="two"),
        "mut0.01": replace(base, mutation=0.01),
        "mut0.10": replace(base, mutation=0.10),
        "decay": replace(base, mutation="decay"),
        "pop10": replace(base, pop_size=10),
        "pop40": replace(base, pop_size=40),
        "elite0": replace(base, elitism=0),
        "elite4": replace(base, elitism=4),
        "mu_plus_lambda": replace(base, survivor="mu_plus_lambda"),
        "beta0.001": replace(base, beta=0.001),
        "beta0.05": replace(base, beta=0.05),
    }


def _job(args):
    cid, params, runs, seed = args
    X_train, X_test, y_train, y_test, _ = get_prepared_data()
    return cid, run_many(X_train, y_train, X_test, y_test, params, runs, base_seed=seed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=15)
    ap.add_argument("--generations", type=int, default=25)
    ap.add_argument("--pop", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    ap.add_argument("--only", nargs="*", default=None, help="run only these config ids")
    ap.add_argument("--workers", type=int, default=None,
                    help="parallel processes (default: number of CPU cores)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    configs = build_configs(GAParams(pop_size=a.pop, generations=a.generations))
    todo = [(cid, p, a.runs, a.seed) for cid, p in configs.items()
            if not (out / f"raw_{cid}.pkl").exists() and (a.only is None or cid in a.only)]
    if todo:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for cid, res in ex.map(_job, todo):
                pickle.dump(res, open(out / f"raw_{cid}.pkl", "wb"))
                print("finished", cid, flush=True)
    missing = [c for c in configs if not (out / f"raw_{c}.pkl").exists()]
    if missing:
        print("still waiting for:", missing); return

    results = {cid: pickle.load(open(out / f"raw_{cid}.pkl", "rb")) for cid in configs}
    X_train, X_test, y_train, y_test, _ = get_prepared_data()
    base = baseline_metrics(X_train, y_train, X_test, y_test)

    rows = []
    for cid, runs in results.items():
        for r in runs:
            rows.append({"config": cid, **{k: v for k, v in r.items() if not k.endswith("_hist")},
                         "features": ";".join(r["features"])})
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_run_results.csv", index=False)

    direction = {"test_acc": "max", "f1": "max", "k": "min", "reduction_pct": "max", "best_fitness": "max"}
    summary = []
    for cid, g in df.groupby("config", sort=False):
        p = configs[cid]
        row = {"config": cid, "selection": p.selection, "crossover": p.crossover,
               "mutation": p.mutation, "pop_size": p.pop_size,
               "elitism": p.elitism, "survivor": p.survivor, "beta": p.beta, "runs": len(g)}
        for m, d in direction.items():
            best, worst = (g[m].max(), g[m].min()) if d == "max" else (g[m].min(), g[m].max())
            row.update({f"{m}_mean": g[m].mean(), f"{m}_std": g[m].std(),
                        f"{m}_best": best, f"{m}_worst": worst})
        summary.append(row)
    summary.append({"config": "baseline_all_30", "selection": "-", "crossover": "-", "mutation": "-", "pop_size": "-",
                    "elitism": "-", "survivor": "-", "beta": "-",
                    "runs": 1, "test_acc_mean": base["test_acc"], "f1_mean": base["f1"],
                    "k_mean": base["k"], "reduction_pct_mean": base["reduction_pct"]})
    sdf = pd.DataFrame(summary)
    sdf.to_csv(out / "summary_by_config.csv", index=False)
    json.dump({"params": asdict(GAParams(pop_size=a.pop, generations=a.generations)),
               "baseline": base, "summary": json.loads(sdf.to_json(orient="records"))},
              open(out / "summary.json", "w"), indent=2)

    freq = pd.Series([f for r in df["features"] for f in r.split(";")]).value_counts()
    (100 * freq / len(df)).round(1).rename("percent_of_runs").to_csv(out / "feature_frequency.csv")
    make_all(results, out / "plots", base, a.runs)

    show = ["config", "test_acc_mean", "test_acc_std", "k_mean", "reduction_pct_mean", "best_fitness_mean"]
    print(sdf[show].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
