# GA-based Feature Selection with a Decision Tree (Breast Cancer dataset)

A Genetic Algorithm (GA) searches for a small subset of the 30 breast-cancer features that keeps a
Decision Tree accurate. A chromosome is a list of 30 bits (1 = feature used, 0 = ignored).

**Fitness = α · CV-accuracy − β · (k / N)**  (α = 1.0, β = 0.01, N = 30, k = selected features)

## Project layout
```
data/breast_cancer_dataset.csv      569 samples, 30 numeric features, binary target
src/source_code.py                  load + validate data, ONE stratified 80/20 split (seed 42)
src/baseline_dt.py                  Decision Tree on all 30 features (benchmark)
src/fitness.py                      fitness = alpha*accuracy - beta*k/N (5-fold stratified CV, train only)
src/genetic_selection.py            chromosome + initial population
src/ga_operators.py                 selection (tournament, roulette) + crossover (single, two-point, uniform)
src/mutation.py                     bit-flip mutation (+ repair of empty chromosomes) and decay schedule
src/ga.py                           main GA loop with elitism, history, final test evaluation
src/run_experiments.py              all experiments -> outputs/ (CSV, JSON, plots)
src/plots.py                        charts
src/gui.py                          basic tkinter GUI
tests/                              unit tests + the team's integration test
diagrams/diagrams.md                GA flowchart, block diagram, use-case diagram (Mermaid)
report/                             report goes here (not written yet)
```

## Setup (VS Code / any terminal, Python 3.10+)
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows      (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```
tkinter ships with the standard Python installer on Windows/macOS (Linux: `sudo apt install python3-tk`).

## Run
```bash
python src/gui.py                                   # GUI
python src/baseline_dt.py                           # baseline only
python src/run_experiments.py --runs 15 --generations 25 --pop 20   # all experiments (a few minutes)
python -m unittest discover tests                   # tests
```
Every run is reproducible: run *r* uses seed `--seed + r`.

## Experiment design
One factor is changed at a time around the base configuration
(tournament k=3, uniform crossover, mutation 0.05, generational replacement with elitism E=2,
crossover rate 0.8, population 20, 25 generations, beta 0.01, 15 independent runs each):

| Factor | Values |
|---|---|
| Parents' selection | tournament, roulette wheel |
| Crossover | single-point, two-point, uniform |
| Mutation | 0.01, 0.05, 0.10, decay 0.10→0.01 |
| Population size | 10, 20, 40 |
| Elitism E | 0, 2, 4 |
| Survivor selection | generational + elitism (E=2), (μ+λ) |
| Penalty weight β | 0.001, 0.01, 0.05 |

The test set is used only once per run, after evolution ends. The same 15 seeds are used for every
configuration. Fitness curves of different β values are not comparable (different scale), so β is
reported with boxplots only.

## Results (15 runs per row, mean ± std; seed 0)
| Configuration | Test accuracy | Features k | Reduction % | Best fitness (train CV) |
|---|---|---|---|---|
| Baseline, all 30 features | 0.9123 | 30 | 0 | – |
| Base (tournament, uniform, 0.05, pop 20, E=2) | 0.9246 ± 0.0168 | 10.8 | 64.0 | 0.9577 |
| Roulette selection | 0.9234 ± 0.0139 | 11.8 | 60.7 | 0.9533 |
| Single-point crossover | 0.9216 ± 0.0240 | 11.2 | 62.7 | 0.9580 |
| Two-point crossover | 0.9193 ± 0.0166 | 10.8 | 64.0 | 0.9589 |
| Mutation 0.01 | 0.9251 ± 0.0181 | 11.9 | 60.4 | 0.9530 |
| Mutation 0.10 | 0.9205 ± 0.0208 | 11.9 | 60.2 | 0.9575 |
| Mutation decay 0.10→0.01 | 0.9187 ± 0.0226 | 10.2 | 66.0 | 0.9578 |
| Population 10 | 0.9263 ± 0.0155 | 12.9 | 57.1 | 0.9541 |
| Population 40 | 0.9175 ± 0.0119 | 10.3 | 65.6 | 0.9614 |
| Elitism E=0 | 0.9187 ± 0.0157 | 11.4 | 62.0 | 0.9528 |
| Elitism E=4 | 0.9246 ± 0.0204 | 12.0 | 60.0 | 0.9567 |
| Survivor (μ+λ) | 0.9205 ± 0.0171 | 11.5 | 61.8 | 0.9587 |
| β = 0.001 | 0.9234 ± 0.0195 | 11.3 | 62.4 | (different scale) |
| β = 0.05 | 0.9205 ± 0.0206 | 7.9 | 73.8 | (different scale) |

Full tables: `outputs/summary_by_config.csv`, `outputs/per_run_results.csv`, `outputs/summary.json`;
charts: `outputs/plots/`. Differences in test accuracy between configurations are smaller than one
standard deviation (the test set has only 114 samples), so they should not be over-interpreted.
Regenerate everything with `python src/run_experiments.py` (numbers may differ slightly between machines).

## Known limitations / to do before submission
* The report (`report/project_report.md`) is **not written yet**; literature-review references must be
  searched and verified manually (Google Scholar) - none are included here.
* Team-member table, printed hard copy and shared-folder short link: placeholders.
* Survivor-selection variants follow the standard textbook names; rename them if the course slides use other names.
* The GUI runs one configuration at a time; the full comparison is run from the command line.
* All results come from one train/test split (seed 42).
