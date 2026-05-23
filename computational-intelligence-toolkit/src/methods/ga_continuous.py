from __future__ import annotations
import numpy as np
from typing import Dict, Any, Optional
from .base import CIMethod, RunResult, timed_run, ProgressCallback
from src.problems.base import ContinuousFunctionProblem

class GAContinuous(CIMethod):
    name = "GA"

    def validate_params(self, params: Dict[str, Any]) -> None:
        for k in ["population_size", "generations", "crossover_rate", "mutation_rate"]:
            if k not in params:
                raise ValueError(f"Missing param: {k}")

    @timed_run
    def run(self, problem: ContinuousFunctionProblem, params: Dict[str, Any], callback: Optional[ProgressCallback] = None) -> RunResult:
        self.validate_params(params)
        pop_size = int(params["population_size"])
        gens = int(params["generations"])
        cxr = float(params["crossover_rate"])
        mut = float(params["mutation_rate"])
        dim = problem.dim
        lo, hi = problem.bounds
        rng = np.random.default_rng(params.get("seed", None))

        pop = rng.uniform(lo, hi, size=(pop_size, dim))
        fit = np.array([problem.evaluate(ind) for ind in pop])

        def tournament():
            k = int(params.get("tournament_size", 3))
            idx = rng.integers(0, pop_size, size=k)
            best = idx[np.argmin(fit[idx])]
            return pop[best].copy()

        best_idx = int(np.argmin(fit))
        best = pop[best_idx].copy()
        best_fit = float(fit[best_idx])
        history = [best_fit]

        for g in range(1, gens + 1):
            new_pop = []
            while len(new_pop) < pop_size:
                p1 = tournament()
                p2 = tournament()
                if rng.random() < cxr:
                    # blend crossover
                    a = rng.random(dim)
                    c1 = a*p1 + (1-a)*p2
                    c2 = a*p2 + (1-a)*p1
                else:
                    c1, c2 = p1, p2

                # mutation (gaussian)
                for c in (c1, c2):
                    if rng.random() < mut:
                        c += rng.normal(0, (hi-lo)*0.05, size=dim)
                    c = np.clip(c, lo, hi)
                    new_pop.append(c)
                    if len(new_pop) >= pop_size:
                        break

            pop = np.array(new_pop)
            fit = np.array([problem.evaluate(ind) for ind in pop])
            b = int(np.argmin(fit))
            if float(fit[b]) < best_fit:
                best_fit = float(fit[b])
                best = pop[b].copy()

            history.append(best_fit)
            if callback and g % max(1, gens//10) == 0:
                callback(g, {"best_fitness": best_fit})

        return RunResult(
            method_name=self.name,
            best_solution=best,
            best_fitness=best_fit,
            convergence_history=history,
            iterations_completed=gens
        )
