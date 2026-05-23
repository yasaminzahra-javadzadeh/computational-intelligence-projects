from __future__ import annotations

import json
import os
import glob
import numpy as np
import matplotlib.pyplot as plt


def load_histories(outputs_dir="outputs"):
    """
    Reads outputs/*_run*.json and returns:
    histories[problem] = list of 1D numpy arrays (each run's convergence_history)
    meta[problem] = dict with method_used, llm_selected
    """
    pattern = os.path.join(outputs_dir, "*_run*.json")
    files = sorted(glob.glob(pattern))

    histories = {}
    meta = {}

    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            obj = json.load(f)

        problem_name = obj.get("problem", {}).get("name", "UNKNOWN")
        result = obj.get("result", {})
        hist = result.get("convergence_history", [])

        if not isinstance(hist, list) or len(hist) == 0:
            continue

        hist = np.array(hist, dtype=float)
        histories.setdefault(problem_name, []).append(hist)

        if problem_name not in meta:
            meta[problem_name] = {
                "method_used": result.get("method_used", "UNKNOWN"),
                "llm_selected": obj.get("llm_decision", {}).get("selected_method", "UNKNOWN"),
            }

    return histories, meta


def pad_to_same_length(arrs: list[np.ndarray]) -> np.ndarray:
    """
    Pad histories to same length by repeating last value.
    Returns 2D array shape (n_runs, T)
    """
    max_len = max(len(a) for a in arrs)
    out = np.zeros((len(arrs), max_len), dtype=float)
    for i, a in enumerate(arrs):
        out[i, : len(a)] = a
        if len(a) < max_len:
            out[i, len(a) :] = a[-1]
    return out


def mean_ci95(x2d: np.ndarray):
    """
    x2d: (n_runs, T)
    returns mean, low, high for 95% CI using normal approx.
    """
    mean = x2d.mean(axis=0)
    n = x2d.shape[0]
    if n <= 1:
        return mean, mean, mean

    std = x2d.std(axis=0, ddof=1)
    half = 1.96 * (std / np.sqrt(n))
    return mean, mean - half, mean + half


def plot_problem(problem_name: str, runs: list[np.ndarray], meta: dict, out_dir: str):
    x2d = pad_to_same_length(runs)
    mean, low, high = mean_ci95(x2d)

    plt.figure()
    plt.plot(mean)
    plt.fill_between(np.arange(len(mean)), low, high, alpha=0.2)

    title = f"{problem_name} | method: {meta.get('method_used','?')} | llm: {meta.get('llm_selected','?')}"
    plt.title(title)
    plt.xlabel("Iteration")
    plt.ylabel("Best Fitness (lower is better)")

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{problem_name}_convergence.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def main():
    outputs_dir = "outputs"
    plots_dir = os.path.join(outputs_dir, "plots")

    histories, meta = load_histories(outputs_dir=outputs_dir)
    if not histories:
        print("No convergence histories found in outputs/*.json")
        return

    for problem_name, runs in histories.items():
        plot_problem(problem_name, runs, meta.get(problem_name, {}), plots_dir)

    print(f"Saved convergence plots to: {plots_dir}")


if __name__ == "__main__":
    main()