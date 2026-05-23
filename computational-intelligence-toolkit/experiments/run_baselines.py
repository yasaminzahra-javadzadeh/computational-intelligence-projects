from __future__ import annotations

import os
import json
import pandas as pd

from src.methods.pso import PSO
from src.methods.ga_continuous import GAContinuous
from src.methods.aco_tsp import ACO
from src.methods.ga_tsp import GATSP
from src.methods.hopfield_tsp import HopfieldTSP
from src.methods.mlp_sklearn import MLPMethod, PerceptronMethod
from src.methods.som_kohonen import SOM

from src.problems.benchmarks import (
    make_function_problem,
    make_random_tsp,
    make_synthetic_classification,
    make_clustering,
)

# -----------------------------
# Baseline parameter presets
# (اگر validate_params ارور داد، همون ارور رو بده تا دقیق فیکسش کنم)
# -----------------------------
BASELINE_PARAMS = {
    "PSO": {"n_particles": 60, "max_iterations": 300, "w": 0.7, "c1": 1.5, "c2": 1.5},
    "GA_CONT": {"population_size": 100, "generations": 200, "crossover_rate": 0.8, "mutation_rate": 0.1},
    "ACO": {"n_ants": 40, "max_iterations": 200, "alpha": 1.0, "beta": 2.5, "evaporation_rate": 0.5, "local_search": True},
    "GA_TSP": {"population_size": 150, "generations": 300, "crossover_rate": 0.9, "mutation_rate": 0.2},
    "Hopfield": {"max_iterations": 5000, "temperature": 1.0},
    "MLP": {"hidden_layers": [64, 32], "activation": "relu", "learning_rate": 0.001, "max_epochs": 300, "batch_size": 32},
    "Perceptron": {},  # ساده
    "Kohonen_SOM": {"map_size": (10, 10), "learning_rate_initial": 0.5, "learning_rate_final": 0.01, "neighborhood_initial": 5.0, "max_epochs": 500},
}

METHODS = {
    "PSO": PSO(),
    "GA_CONT": GAContinuous(),
    "ACO": ACO(),
    "GA_TSP": GATSP(),
    "Hopfield": HopfieldTSP(),
    "MLP": MLPMethod(),
    "Perceptron": PerceptronMethod(),
    "Kohonen_SOM": SOM(),
}

def save_run_json(out_dir: str, problem, method_name: str, run_id: int, rr):
    os.makedirs(out_dir, exist_ok=True)
    fp = os.path.join(out_dir, f"{problem.spec.name}_{method_name}_run{run_id}.json")
    with open(fp, "w", encoding="utf-8") as f:
        json.dump({
            "problem": problem.describe(),
            "method": method_name,
            "result": {
                "method_used": rr.method_name,
                "best_fitness": rr.best_fitness,
                "best_solution": str(rr.best_solution)[:2000],
                "time": rr.computation_time,
                "iterations": rr.iterations_completed,
                "metrics": rr.metrics,
                "convergence_history": rr.convergence_history[:500],
            },
        }, f, indent=2, ensure_ascii=False)

def main():
    os.makedirs("outputs", exist_ok=True)
    out_dir = os.path.join("outputs", "baselines")
    os.makedirs(out_dir, exist_ok=True)

    # همون مسئله‌هایی که run_all داری
    problems = [
        make_function_problem("rastrigin", dim=10),
        make_function_problem("ackley", dim=10),
        make_function_problem("rosenbrock", dim=10),
        make_random_tsp(n=30, seed=1),
        make_synthetic_classification(seed=1),
        make_clustering(seed=1),
    ]

    # برای هر مسئله چه baselineهایی می‌خوایم
    baselines_per_problem = {
        "rastrigin": ["PSO", "GA_CONT"],
        "ackley": ["PSO", "GA_CONT"],
        "rosenbrock": ["PSO", "GA_CONT"],
        "RandomTSP30": ["ACO", "GA_TSP", "Hopfield"],
        "TitanicLike": ["MLP", "Perceptron"],
        "SyntheticBlobs": ["Kohonen_SOM"],
    }

    records = []

    for p in problems:
        pname = p.spec.name
        method_list = baselines_per_problem.get(pname, [])
        if not method_list:
            continue

        for method_key in method_list:
            method = METHODS[method_key]
            base_params = dict(BASELINE_PARAMS.get(method_key, {}))

            for run_id in range(1, 6):
                params = dict(base_params)
                params["seed"] = 100 + run_id

                rr = method.run(p, params)

                # ذخیره JSON
                save_run_json(out_dir, p, method_key, run_id, rr)

                rec = {
                    "problem": pname,
                    "problem_type": p.spec.problem_type,
                    "baseline_method": method_key,
                    "best_fitness": rr.best_fitness,
                    "time": rr.computation_time,
                    "iterations": rr.iterations_completed,
                }
                # اگر metric ML داشتیم
                if isinstance(rr.metrics, dict):
                    if "accuracy" in rr.metrics:
                        rec["accuracy"] = rr.metrics["accuracy"]
                    if "f1" in rr.metrics:
                        rec["f1"] = rr.metrics["f1"]

                records.append(rec)

    df = pd.DataFrame(records)
    df.to_csv("outputs/baselines_summary.csv", index=False)

    agg = df.groupby(["problem", "baseline_method"]).agg(
        best_mean=("best_fitness", "mean"),
        best_std=("best_fitness", "std"),
        time_mean=("time", "mean"),
        time_std=("time", "std"),
    ).reset_index()
    agg.to_csv("outputs/baselines_stats.csv", index=False)

    print("Saved outputs/baselines_summary.csv")
    print("Saved outputs/baselines_stats.csv")
    print(f"Saved per-run JSONs in: {out_dir}")

if __name__ == "__main__":
    main()