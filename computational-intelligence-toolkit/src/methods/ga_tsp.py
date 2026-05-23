from __future__ import annotations
import numpy as np
from typing import Dict, Any, Optional
from .base import CIMethod, RunResult, timed_run, ProgressCallback
from src.problems.base import TSPProblem

def tour_length(tour, D):
    n = len(tour)
    s = 0.0
    for i in range(n):
        s += D[tour[i], tour[(i+1)%n]]
    return float(s)

def ox_crossover(p1, p2, rng):
    n = len(p1)
    a, b = sorted(rng.choice(n, size=2, replace=False))
    child = -np.ones(n, dtype=int)
    child[a:b+1] = p1[a:b+1]
    fill = [x for x in p2 if x not in child]
    idx = 0
    for i in range(n):
        if child[i] == -1:
            child[i] = fill[idx]
            idx += 1
    return child

def swap_mutation(tour, rng):
    n = len(tour)
    i, j = rng.choice(n, size=2, replace=False)
    t = tour.copy()
    t[i], t[j] = t[j], t[i]
    return t

class GATSP(CIMethod):
    name = "GA"

    def validate_params(self, params: Dict[str, Any]) -> None:
        for k in ["population_size", "generations", "crossover_rate", "mutation_rate"]:
            if k not in params:
                raise ValueError(f"Missing param: {k}")

    @timed_run
    def run(self, problem: TSPProblem, params: Dict[str, Any], callback: Optional[ProgressCallback] = None) -> RunResult:
        self.validate_params(params)
        D = problem.D
        n = problem.n
        pop_size = int(params["population_size"])
        gens = int(params["generations"])
        cxr = float(params["crossover_rate"])
        mut = float(params["mutation_rate"])
        elitism = int(params.get("elitism", 2))
        rng = np.random.default_rng(params.get("seed", None))

        pop = np.array([rng.permutation(n) for _ in range(pop_size)])
        fit = np.array([tour_length(ind, D) for ind in pop])

        def tournament(k=3):
            idx = rng.integers(0, pop_size, size=k)
            best = idx[np.argmin(fit[idx])]
            return pop[best].copy()

        best_idx = int(np.argmin(fit))
        best = pop[best_idx].copy()
        best_fit = float(fit[best_idx])
        history = [best_fit]

        for g in range(1, gens+1):
            # elitism
            elite_idx = np.argsort(fit)[:elitism]
            new_pop = [pop[i].copy() for i in elite_idx]

            while len(new_pop) < pop_size:
                p1 = tournament(int(params.get("tournament_size", 3)))
                p2 = tournament(int(params.get("tournament_size", 3)))
                if rng.random() < cxr:
                    c = ox_crossover(p1, p2, rng)
                else:
                    c = p1.copy()
                if rng.random() < mut:
                    c = swap_mutation(c, rng)
                new_pop.append(c)

            pop = np.array(new_pop)
            fit = np.array([tour_length(ind, D) for ind in pop])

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
            iterations_completed=gens,
            metrics={"n_cities": n}
        )
