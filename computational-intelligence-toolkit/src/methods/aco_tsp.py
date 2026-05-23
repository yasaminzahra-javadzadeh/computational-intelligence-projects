from __future__ import annotations
import numpy as np
from typing import Dict, Any, Optional
from .base import CIMethod, RunResult, timed_run, ProgressCallback
from src.problems.base import TSPProblem

def two_opt(tour, D):
    n = len(tour)
    improved = True
    best = tour.copy()
    best_len = tour_length(best, D)
    while improved:
        improved = False
        for i in range(1, n-2):
            for j in range(i+1, n-1):
                cand = best.copy()
                cand[i:j+1] = cand[i:j+1][::-1]
                cand_len = tour_length(cand, D)
                if cand_len < best_len:
                    best, best_len = cand, cand_len
                    improved = True
    return best, best_len

def tour_length(tour, D):
    n = len(tour)
    s = 0.0
    for i in range(n):
        s += D[tour[i], tour[(i+1)%n]]
    return float(s)

class ACO(CIMethod):
    name = "ACO"

    def validate_params(self, params: Dict[str, Any]) -> None:
        for k in ["n_ants", "max_iterations", "alpha", "beta", "evaporation_rate"]:
            if k not in params:
                raise ValueError(f"Missing param: {k}")

    @timed_run
    def run(self, problem: TSPProblem, params: Dict[str, Any], callback: Optional[ProgressCallback] = None) -> RunResult:
        self.validate_params(params)
        D = problem.D
        n = problem.n
        n_ants = int(params["n_ants"])
        iters = int(params["max_iterations"])
        alpha = float(params["alpha"])
        beta = float(params["beta"])
        rho = float(params["evaporation_rate"])
        q = float(params.get("q", 1.0))
        local_search = bool(params.get("local_search", True))
        rng = np.random.default_rng(params.get("seed", None))

        # heuristic: 1 / distance
        eta = 1.0 / (D + 1e-12)
        tau = np.full((n, n), float(params.get("initial_pheromone", 0.1)))

        best_tour = None
        best_len = float("inf")
        history = []

        for t in range(1, iters + 1):
            all_tours = []
            all_lens = []

            for _ in range(n_ants):
                start = int(rng.integers(0, n))
                tour = [start]
                unvisited = set(range(n))
                unvisited.remove(start)

                while unvisited:
                    i = tour[-1]
                    candidates = np.array(list(unvisited), dtype=int)
                    probs = (tau[i, candidates] ** alpha) * (eta[i, candidates] ** beta)
                    probs = probs / probs.sum()
                    nxt = int(rng.choice(candidates, p=probs))
                    tour.append(nxt)
                    unvisited.remove(nxt)

                tour = np.array(tour, dtype=int)
                L = tour_length(tour, D)

                if local_search:
                    tour, L = two_opt(tour, D)

                all_tours.append(tour)
                all_lens.append(L)

                if L < best_len:
                    best_len = L
                    best_tour = tour.copy()

            # pheromone evaporation
            tau *= (1 - rho)

            # deposit pheromone (best of iteration)
            idx = int(np.argmin(all_lens))
            tour = all_tours[idx]
            L = all_lens[idx]
            deposit = q / (L + 1e-12)
            for i in range(n):
                a = tour[i]
                b = tour[(i+1) % n]
                tau[a, b] += deposit
                tau[b, a] += deposit

            history.append(best_len)
            if callback and t % max(1, iters//10) == 0:
                callback(t, {"best_fitness": best_len})

        return RunResult(
            method_name=self.name,
            best_solution=best_tour,
            best_fitness=best_len,
            convergence_history=history,
            iterations_completed=iters,
            metrics={"n_cities": n}
        )
