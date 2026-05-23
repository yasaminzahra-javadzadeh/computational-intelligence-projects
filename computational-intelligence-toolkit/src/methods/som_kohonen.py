from __future__ import annotations
import numpy as np
from typing import Dict, Any, Optional
from .base import CIMethod, RunResult, timed_run, ProgressCallback
from src.problems.base import ClusteringProblem

class SOM(CIMethod):
    name = "Kohonen_SOM"

    @timed_run
    def run(self, problem: ClusteringProblem, params: Dict[str, Any], callback: Optional[ProgressCallback] = None) -> RunResult:
        X = np.asarray(problem.X, dtype=float)
        rng = np.random.default_rng(params.get("seed", None))

        map_size = params.get("map_size", (10, 10))
        h, w = int(map_size[0]), int(map_size[1])
        max_epochs = int(params.get("max_epochs", 500))
        lr0 = float(params.get("learning_rate_initial", 0.5))
        lr1 = float(params.get("learning_rate_final", 0.01))
        nb0 = float(params.get("neighborhood_initial", 5.0))

        # weights
        weights = rng.normal(0, 1, size=(h, w, X.shape[1]))
        # grid coords
        gx, gy = np.meshgrid(np.arange(w), np.arange(h))
        coords = np.stack([gy, gx], axis=-1)  # (h,w,2)

        def bmu(x):
            d = np.linalg.norm(weights - x, axis=2)
            idx = np.unravel_index(np.argmin(d), (h, w))
            return idx  # (i,j)

        history = []
        for ep in range(1, max_epochs + 1):
            lr = lr0 + (lr1 - lr0) * (ep / max_epochs)
            nb = nb0 * (1 - ep / max_epochs) + 1e-6
            # shuffle
            for x in rng.permutation(X):
                i, j = bmu(x)
                c = np.array([i, j])
                dist2 = np.sum((coords - c) ** 2, axis=2)
                h_ = np.exp(-dist2 / (2 * (nb ** 2)))
                weights += (lr * h_)[..., None] * (x - weights)

            # simple quantization error
            qe = 0.0
            for x in X:
                i, j = bmu(x)
                qe += np.linalg.norm(x - weights[i, j])
            qe /= len(X)
            history.append(float(qe))

            if callback and ep % max(1, max_epochs//10) == 0:
                callback(ep, {"quantization_error": float(qe)})

        # Convert SOM nodes to labels by BMU index (flatten)
        labels = []
        for x in X:
            i, j = bmu(x)
            labels.append(i*w + j)
        labels = np.array(labels, dtype=int)

        return RunResult(
            method_name=self.name,
            best_solution=labels,
            best_fitness=float(-history[-1]),  # higher better (neg error)
            convergence_history=history,
            iterations_completed=max_epochs,
            metrics={"map_size": map_size, "final_quantization_error": float(history[-1])}
        )
