from __future__ import annotations
import numpy as np
from typing import Dict, Any, Optional
from .base import CIMethod, RunResult, timed_run, ProgressCallback
from src.problems.base import TSPProblem

class HopfieldTSP(CIMethod):
    name = "Hopfield"

    @timed_run
    def run(self, problem: TSPProblem, params: Dict[str, Any], callback: Optional[ProgressCallback] = None) -> RunResult:
        # Very simple heuristic: random-restart nearest-neighbor baseline
        rng = np.random.default_rng(params.get("seed", None))
        D = problem.D
        n = problem.n
        restarts = int(params.get("max_iterations", 100))

        def nn(start):
            unv = set(range(n))
            tour = [start]
            unv.remove(start)
            while unv:
                i = tour[-1]
                nxt = min(unv, key=lambda j: D[i, j])
                tour.append(nxt)
                unv.remove(nxt)
            return np.array(tour, dtype=int)

        best_tour = None
        best_len = float("inf")
        history = []

        for t in range(1, restarts + 1):
            start = int(rng.integers(0, n))
            tour = nn(start)
            L = problem.tour_length(tour)
            if L < best_len:
                best_len = L
                best_tour = tour
            history.append(best_len)
            if callback and t % max(1, restarts//10) == 0:
                callback(t, {"best_fitness": best_len})

        return RunResult(
            method_name=self.name,
            best_solution=best_tour,
            best_fitness=best_len,
            convergence_history=history,
            iterations_completed=restarts
        )
