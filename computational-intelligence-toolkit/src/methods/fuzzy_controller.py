from __future__ import annotations
from typing import Dict, Any, Optional
import numpy as np
from .base import CIMethod, RunResult, timed_run, ProgressCallback
from src.problems.base import ContinuousFunctionProblem

class FuzzyController(CIMethod):
    name = "FuzzyController"

    @timed_run
    def run(self, problem: ContinuousFunctionProblem, params: Dict[str, Any], callback: Optional[ProgressCallback] = None) -> RunResult:
        # Demo: fuzzy-guided random search (toy)
        rng = np.random.default_rng(params.get("seed", None))
        iters = int(params.get("max_iterations", 300))
        lo, hi = problem.bounds
        dim = problem.dim

        best_x = None
        best_f = float("inf")
        history = []

        # Fuzzy idea: if improvement is "good", explore near; else explore far
        step_small = (hi - lo) * 0.05
        step_large = (hi - lo) * 0.25

        x = rng.uniform(lo, hi, size=dim)
        f = problem.evaluate(x)
        best_x, best_f = x.copy(), f

        for t in range(1, iters + 1):
            # membership: improvement
            # define "good" if f decreased a lot compared to best_f
            improv = max(0.0, (best_f - f))
            good = min(1.0, improv / (abs(best_f) + 1e-6))

            step = good * step_small + (1 - good) * step_large
            x_new = x + rng.normal(0, step, size=dim)
            x_new = np.clip(x_new, lo, hi)
            f_new = problem.evaluate(x_new)

            if f_new < f:
                x, f = x_new, f_new
            if f < best_f:
                best_x, best_f = x.copy(), f

            history.append(best_f)
            if callback and t % max(1, iters//10) == 0:
                callback(t, {"best_fitness": best_f})

        return RunResult(
            method_name=self.name,
            best_solution=best_x,
            best_fitness=float(best_f),
            convergence_history=history,
            iterations_completed=iters,
            metrics={"note": "demo fuzzy-guided random search"}
        )
