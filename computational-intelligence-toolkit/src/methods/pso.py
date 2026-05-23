from __future__ import annotations
import numpy as np
from typing import Dict, Any, Optional
from .base import CIMethod, RunResult, timed_run, ProgressCallback
from src.problems.base import ContinuousFunctionProblem

class PSO(CIMethod):
    name = "PSO"

    def validate_params(self, params: Dict[str, Any]) -> None:
        for k in ["n_particles", "max_iterations", "w", "c1", "c2"]:
            if k not in params:
                raise ValueError(f"Missing param: {k}")

    @timed_run
    def run(self, problem: ContinuousFunctionProblem, params: Dict[str, Any], callback: Optional[ProgressCallback] = None) -> RunResult:
        self.validate_params(params)
        n = int(params["n_particles"])
        iters = int(params["max_iterations"])
        w = float(params["w"])
        c1 = float(params["c1"])
        c2 = float(params["c2"])
        bounds = problem.bounds
        dim = problem.dim

        rng = np.random.default_rng(params.get("seed", None))
        lo, hi = bounds
        X = rng.uniform(lo, hi, size=(n, dim))
        V = rng.uniform(-(hi-lo), (hi-lo), size=(n, dim)) * 0.1

        pbest = X.copy()
        pbest_fit = np.array([problem.evaluate(x) for x in X])
        g_idx = int(np.argmin(pbest_fit))
        gbest = pbest[g_idx].copy()
        gbest_fit = float(pbest_fit[g_idx])

        history = [gbest_fit]

        for t in range(1, iters + 1):
            r1 = rng.random((n, dim))
            r2 = rng.random((n, dim))
            V = w*V + c1*r1*(pbest - X) + c2*r2*(gbest - X)
            X = X + V
            X = np.clip(X, lo, hi)

            fits = np.array([problem.evaluate(x) for x in X])
            improved = fits < pbest_fit
            pbest[improved] = X[improved]
            pbest_fit[improved] = fits[improved]

            g_idx = int(np.argmin(pbest_fit))
            if float(pbest_fit[g_idx]) < gbest_fit:
                gbest_fit = float(pbest_fit[g_idx])
                gbest = pbest[g_idx].copy()

            history.append(gbest_fit)
            if callback and t % max(1, iters//10) == 0:
                callback(t, {"best_fitness": gbest_fit})

        return RunResult(
            method_name=self.name,
            best_solution=gbest,
            best_fitness=gbest_fit,
            convergence_history=history,
            iterations_completed=iters,
            metrics={"dim": dim, "bounds": bounds}
        )
