# experiments/run_all.py
from __future__ import annotations

import json
import os
import pandas as pd

from src.orchestrator.groq_llm import GroqLLM
from src.orchestrator.orchestrator import Orchestrator
from src.problems.benchmarks import (
    make_function_problem,
    make_random_tsp,
    make_synthetic_classification,
    make_clustering,
)


def main():
    os.makedirs("outputs", exist_ok=True)

    # LLM + Orchestrator
    llm = GroqLLM(model="llama-3.1-8b-instant")
    orch = Orchestrator(llm)

    experiments = []

    # Problems (طبق پروژه)
    problems = [
        make_function_problem("ackley", dim=10),
        make_function_problem("rastrigin", dim=10),
        make_function_problem("rosenbrock", dim=10),
        make_random_tsp(n=30, seed=1),
        make_synthetic_classification(seed=1),
        make_clustering(seed=1),
    ]

    # 5 runs per problem
    for p in problems:
        for run_id in range(1, 6):
            out = orch.run(p, seed=100 + run_id)
            rr = out.run_result

            rec = {
                "problem": p.spec.name,
                "problem_type": p.spec.problem_type,
                "method": rr.method_name,
                "best_fitness": rr.best_fitness,
                "time": rr.computation_time,
                "iterations": rr.iterations_completed,
                "llm_selected": out.llm_decision.get("selected_method"),
                "llm_confidence": out.llm_decision.get("confidence"),
            }

            if "accuracy" in rr.metrics:
                rec["accuracy"] = rr.metrics.get("accuracy")
                rec["f1"] = rr.metrics.get("f1")

            experiments.append(rec)

            # per-run JSON
            with open(
                f"outputs/{p.spec.name}_run{run_id}.json",
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(
                    {
                        "problem": p.describe(),
                        "llm_decision": out.llm_decision,
                        "result": {
                            "method_used": rr.method_name,
                            "best_fitness": rr.best_fitness,
                            "best_solution": str(rr.best_solution)[:2000],
                            "time": rr.computation_time,
                            "iterations": rr.iterations_completed,
                            "metrics": rr.metrics,
                            "convergence_history": rr.convergence_history,
                        },
                        "interpretation": out.interpretation,
                        "recommendations": out.recommendations,
                    },
                    f,
                    indent=2,
                    ensure_ascii=False,
                )

    # summary CSV
    df = pd.DataFrame(experiments)
    df.to_csv("outputs/summary.csv", index=False)

    # summary stats
    agg = (
        df.groupby(["problem", "llm_selected"])
        .agg(
            best_mean=("best_fitness", "mean"),
            best_std=("best_fitness", "std"),
            time_mean=("time", "mean"),
        )
        .reset_index()
    )
    agg.to_csv("outputs/summary_stats.csv", index=False)

    print("Saved outputs/summary.csv and outputs/summary_stats.csv")


if __name__ == "__main__":
    main()