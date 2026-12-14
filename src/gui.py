"""Basic GUI (tkinter) for GA feature selection.   Launch from the repo root:  python src/gui.py

Lets the user: load/verify the dataset, choose the test-split size, set the GA parameters,
run the all-features baseline and the GA (several independent runs), see the results
(accuracy, feature reduction, selected feature names, convergence plot) and browse the
charts produced by ``run_experiments.py``.
"""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

import matplotlib
matplotlib.use("TkAgg")
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from ga import CROSSOVERS, GAParams, baseline_metrics, run_many
from source_code import DATA_PATH, dataset_summary, get_prepared_data, load_dataset

PLOTS_DIR = Path(__file__).resolve().parent.parent / "outputs" / "plots"


class StopRequested(Exception):
    """Raised inside the progress callback when the user presses Stop."""


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("GA Feature Selection (Decision Tree) - Breast Cancer")
        self.geometry("1180x780")
        self.q: "queue.Queue" = queue.Queue()
        self.stop_event = threading.Event()
        self.data = None          # (X_train, X_test, y_train, y_test)
        self.total_steps = 1
        self.vars = {k: tk.StringVar(value=v) for k, v in {
            "path": str(DATA_PATH), "test_size": "0.2", "selection": "tournament",
            "crossover": "uniform", "mutation": "0.05", "pop": "20", "gens": "25",
            "runs": "5", "alpha": "1.0", "beta": "0.01", "tk": "3", "elite": "2",
            "cxrate": "0.8", "seed": "0", "survivor": "generational"}.items()}
        self._build()
        self.after(100, self._poll)

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        left = ttk.Frame(self, padding=8); left.pack(side="left", fill="y")
        right = ttk.Frame(self, padding=8); right.pack(side="left", fill="both", expand=True)

        box = ttk.LabelFrame(left, text="1. Dataset & validation", padding=6); box.pack(fill="x")
        ttk.Entry(box, textvariable=self.vars["path"], width=34).grid(row=0, column=0, columnspan=2)
        ttk.Button(box, text="Browse...", command=self._browse).grid(row=0, column=2, padx=3)
        ttk.Label(box, text="Test split size").grid(row=1, column=0, sticky="w")
        ttk.Combobox(box, textvariable=self.vars["test_size"], width=6, state="readonly",
                     values=["0.1", "0.2", "0.25", "0.3"]).grid(row=1, column=1, sticky="w")
        ttk.Button(box, text="Load & verify", command=self._load).grid(row=1, column=2, pady=3)
        ttk.Label(box, text="Fitness validation: 5-fold stratified CV on the training set\n"
                            "(fixed in fitness.py); test set used once at the end.",
                  foreground="#555").grid(row=2, column=0, columnspan=3, sticky="w")

        p = ttk.LabelFrame(left, text="2. GA parameters", padding=6); p.pack(fill="x", pady=6)
        rows = [("Selection", "selection", ["tournament", "roulette"]),
                ("Crossover", "crossover", list(CROSSOVERS)),
                ("Mutation rate", "mutation", ["0.01", "0.05", "0.10", "decay"]),
                ("Survivor selection", "survivor", ["generational", "mu_plus_lambda"])]
        r = 0
        for label, key, vals in rows:
            ttk.Label(p, text=label).grid(row=r, column=0, sticky="w")
            ttk.Combobox(p, textvariable=self.vars[key], values=vals, width=12).grid(row=r, column=1, pady=1)
            r += 1
        for label, key in [("Population size", "pop"), ("Generations", "gens"), ("Number of runs", "runs"),
                           ("Alpha (accuracy weight)", "alpha"), ("Beta (feature penalty)", "beta"),
                           ("Tournament size k", "tk"), ("Elitism E (generational only)", "elite"),
                           ("Crossover rate", "cxrate"), ("Seed", "seed")]:
            ttk.Label(p, text=label).grid(row=r, column=0, sticky="w")
            ttk.Entry(p, textvariable=self.vars[key], width=14).grid(row=r, column=1, pady=1)
            r += 1
        ttk.Label(p, text="Mutation 'decay' = 0.10 -> 0.01 linearly.", foreground="#555").grid(
            row=r, column=0, columnspan=2, sticky="w")

        b = ttk.LabelFrame(left, text="3. Run", padding=6); b.pack(fill="x")
        self.run_btn = ttk.Button(b, text="Run baseline + GA", command=self._start); self.run_btn.pack(fill="x")
        self.stop_btn = ttk.Button(b, text="Stop", command=self.stop_event.set, state="disabled")
        self.stop_btn.pack(fill="x", pady=2)
        ttk.Button(b, text="View experiment charts", command=self._charts).pack(fill="x")
        self.bar = ttk.Progressbar(b, maximum=100); self.bar.pack(fill="x", pady=4)
        self.status = ttk.Label(b, text="Load the dataset first."); self.status.pack(anchor="w")

        self.text = scrolledtext.ScrolledText(right, height=17, font=("Consolas", 10)); self.text.pack(fill="x")
        self.fig = Figure(figsize=(6.2, 3.6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_title("Convergence (appears after a run)"); self.fig.tight_layout()
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, pady=6)

    def _log(self, msg: str, clear: bool = False) -> None:
        if clear:
            self.text.delete("1.0", "end")
        self.text.insert("end", msg + "\n"); self.text.see("end")

    # ---------------------------------------------------------------- dataset
    def _browse(self) -> None:
        f = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
        if f:
            self.vars["path"].set(f)

    def _load(self) -> bool:
        try:
            X, y = load_dataset(self.vars["path"].get())
            X_train, X_test, y_train, y_test, _ = get_prepared_data(
                random_state=42, test_size=float(self.vars["test_size"].get()),
                path=self.vars["path"].get())
        except Exception as e:  # noqa: BLE001 - show any problem to the user
            messagebox.showerror("Dataset error", str(e)); return False
        self.data = (X_train, X_test, y_train, y_test)
        s = dataset_summary(X, y)
        self._log("=== Dataset verified ===", clear=True)
        self._log(f"Samples: {s['samples']}   Features: {s['features']}   "
                  f"Benign(1): {s['benign_1']}   Malignant(0): {s['malignant_0']}   Missing values: 0")
        self._log(f"Stratified split -> train: {len(X_train)}  test: {len(X_test)}")
        if (s["samples"], s["features"]) != (569, 30):
            self._log("Note: expected 569 samples x 30 features for the breast cancer dataset.")
        self.status.config(text="Dataset ready.")
        return True

    # -------------------------------------------------------------------- run
    def _params(self) -> GAParams:
        v = self.vars
        p = GAParams(selection=v["selection"].get(), crossover=v["crossover"].get(),
                     mutation=v["mutation"].get().strip(), pop_size=int(v["pop"].get()),
                     generations=int(v["gens"].get()), crossover_rate=float(v["cxrate"].get()),
                     elitism=int(v["elite"].get()), survivor=v["survivor"].get(), tournament_size=int(v["tk"].get()),
                     alpha=float(v["alpha"].get()), beta=float(v["beta"].get()))
        p.validate()
        return p

    def _start(self) -> None:
        if self.data is None and not self._load():
            return
        try:
            params, n_runs, seed = self._params(), int(self.vars["runs"].get()), int(self.vars["seed"].get())
            if n_runs < 1:
                raise ValueError("Number of runs must be >= 1")
        except ValueError as e:
            messagebox.showerror("Invalid parameter", str(e)); return
        self.total_steps = n_runs * params.generations
        self.stop_event.clear()
        self.run_btn.config(state="disabled"); self.stop_btn.config(state="normal")
        self._log(f"\nRunning {n_runs} GA run(s): {params}", clear=False)
        threading.Thread(target=self._work, args=(params, n_runs, seed), daemon=True).start()

    def _work(self, params: GAParams, n_runs: int, seed: int) -> None:
        try:
            X_train, X_test, y_train, y_test = self.data
            self.q.put(("baseline", baseline_metrics(X_train, y_train, X_test, y_test)))

            def progress(run, gen, best, avg):
                if self.stop_event.is_set():
                    raise StopRequested()
                self.q.put(("progress", run, gen, best))

            runs = run_many(X_train, y_train, X_test, y_test, params, n_runs, base_seed=seed,
                            progress=progress)
            self.q.put(("done", params, runs))
        except StopRequested:
            self.q.put(("stopped",))
        except Exception as e:  # noqa: BLE001
            self.q.put(("error", str(e)))

    def _poll(self) -> None:
        try:
            while True:
                msg = self.q.get_nowait()
                kind = msg[0]
                if kind == "baseline":
                    self.baseline = msg[1]
                elif kind == "progress":
                    _, run, gen, best = msg
                    self.bar["value"] = 100 * (run * (self.total_steps // max(1, int(self.vars["runs"].get())))
                                               + gen + 1) / self.total_steps
                    self.status.config(text=f"Run {run + 1}, generation {gen + 1}, best fitness {best:.4f}")
                elif kind == "done":
                    self._show(msg[1], msg[2]); self._finish("Finished.")
                elif kind == "stopped":
                    self._log("Stopped by the user."); self._finish("Stopped.")
                elif kind == "error":
                    messagebox.showerror("Error", msg[1]); self._finish("Error.")
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _finish(self, text: str) -> None:
        self.run_btn.config(state="normal"); self.stop_btn.config(state="disabled")
        self.status.config(text=text); self.bar["value"] = 100 if text == "Finished." else 0

    # ---------------------------------------------------------------- results
    def _show(self, params: GAParams, runs: list) -> None:
        b = self.baseline
        acc = np.array([r["test_acc"] for r in runs]); k = np.array([r["k"] for r in runs])
        red = np.array([r["reduction_pct"] for r in runs]); f1 = np.array([r["f1"] for r in runs])
        best = max(runs, key=lambda r: r["best_fitness"])  # chosen by TRAINING cross-validation
        self._log("\n=== Baseline: Decision Tree, all features (test set) ===")
        self._log(f"Accuracy {b['test_acc']:.4f} | Precision {b['precision']:.4f} | "
                  f"Recall {b['recall']:.4f} | F1 {b['f1']:.4f} | features {b['k']} | reduction 0%")
        self._log(f"=== GA: {len(runs)} independent run(s) ===")
        self._log(f"Test accuracy : mean {acc.mean():.4f} ± {acc.std(ddof=1) if len(acc) > 1 else 0:.4f}"
                  f" | best {acc.max():.4f} | worst {acc.min():.4f}")
        self._log(f"F1            : mean {f1.mean():.4f}")
        self._log(f"Features (k)  : mean {k.mean():.1f} | best (min) {k.min()} | worst (max) {k.max()}")
        self._log(f"Reduction     : mean {red.mean():.1f}%  (best {red.max():.1f}%)")
        self._log(f"Best run (highest training-CV fitness {best['best_fitness']:.4f}): k={best['k']}, "
                  f"test acc {best['test_acc']:.4f}, reduction {best['reduction_pct']:.1f}%")
        self._log("Selected features: " + ", ".join(best["features"]))
        self.ax.clear()
        x = np.arange(1, params.generations + 1)
        for key, label in (("best_hist", "Best fitness"), ("avg_hist", "Average fitness")):
            h = np.array([r[key] for r in runs])
            self.ax.plot(x, h.mean(0), label=label)
            self.ax.fill_between(x, h.mean(0) - h.std(0), h.mean(0) + h.std(0), alpha=0.15)
        self.ax.set_title(f"Convergence (mean over {len(runs)} runs)")
        self.ax.set_xlabel("Generation"); self.ax.set_ylabel("Fitness"); self.ax.legend()
        self.fig.tight_layout(); self.canvas.draw()

    def _charts(self) -> None:
        files = sorted(PLOTS_DIR.glob("*.png"))
        if not files:
            messagebox.showinfo("No charts yet", "Run  python src/run_experiments.py  first "
                                "(it saves the comparison charts in outputs/plots).")
            return
        from PIL import Image, ImageTk
        win = tk.Toplevel(self); win.title("Experiment charts")
        names = [f.name for f in files]
        var = tk.StringVar(value=names[0])
        combo = ttk.Combobox(win, textvariable=var, values=names, state="readonly", width=40); combo.pack(pady=4)
        label = ttk.Label(win); label.pack()

        def show(_=None):
            img = Image.open(PLOTS_DIR / var.get()); img.thumbnail((1000, 650))
            label.photo = ImageTk.PhotoImage(img); label.config(image=label.photo)
        combo.bind("<<ComboboxSelected>>", show); show()


if __name__ == "__main__":
    App().mainloop()
