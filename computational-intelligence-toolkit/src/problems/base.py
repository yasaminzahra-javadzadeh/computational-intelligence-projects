from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, Tuple, Optional
import numpy as np

@dataclass
class ProblemSpec:
    problem_type: str  # optimization / classification / clustering
    subtype: str       # continuous / combinatorial / supervised / unsupervised
    name: str
    preference: str = "quality"  # quality | speed

class Problem:
    spec: ProblemSpec

    def describe(self) -> Dict[str, Any]:
        """Return a dict that can be shown to LLM (or orchestrator)."""
        raise NotImplementedError

# ---------- Optimization (continuous) ----------
class ContinuousFunctionProblem(Problem):
    def __init__(self, func, bounds: Tuple[float, float], dim: int, name: str):
        self.func = func
        self.bounds = bounds
        self.dim = dim
        self.spec = ProblemSpec(
            problem_type="optimization",
            subtype="continuous",
            name=name,
            preference="quality"
        )

    def describe(self) -> Dict[str, Any]:
        return {
            "problem_type": self.spec.problem_type,
            "subtype": self.spec.subtype,
            "name": self.spec.name,
            "dim": self.dim,
            "bounds": self.bounds,
        }

    def evaluate(self, x: np.ndarray) -> float:
        return float(self.func(x))

# ---------- TSP ----------
class TSPProblem(Problem):
    def __init__(self, dist_matrix: np.ndarray, name="TSP"):
        self.D = dist_matrix
        self.n = dist_matrix.shape[0]
        self.spec = ProblemSpec(
            problem_type="optimization",
            subtype="combinatorial",
            name=name,
            preference="quality"
        )

    def describe(self) -> Dict[str, Any]:
        return {
            "problem_type": self.spec.problem_type,
            "subtype": self.spec.subtype,
            "name": self.spec.name,
            "n_cities": self.n,
        }

    def tour_length(self, tour: np.ndarray) -> float:
        n = self.n
        length = 0.0
        for i in range(n):
            length += self.D[tour[i], tour[(i+1) % n]]
        return float(length)

# ---------- Classification ----------
class ClassificationProblem(Problem):
    def __init__(self, X, y, name="Classification"):
        self.X = X
        self.y = y
        self.spec = ProblemSpec(
            problem_type="classification",
            subtype="supervised",
            name=name,
            preference="quality"
        )

    def describe(self) -> Dict[str, Any]:
        return {
            "problem_type": self.spec.problem_type,
            "subtype": self.spec.subtype,
            "name": self.spec.name,
            "n_samples": int(self.X.shape[0]),
            "n_features": int(self.X.shape[1]),
            "n_classes": int(len(set(self.y))),
        }

# ---------- Clustering ----------
class ClusteringProblem(Problem):
    def __init__(self, X, name="Clustering"):
        self.X = X
        self.spec = ProblemSpec(
            problem_type="clustering",
            subtype="unsupervised",
            name=name,
            preference="quality"
        )

    def describe(self) -> Dict[str, Any]:
        return {
            "problem_type": self.spec.problem_type,
            "subtype": self.spec.subtype,
            "name": self.spec.name,
            "n_samples": int(self.X.shape[0]),
            "n_features": int(self.X.shape[1]),
        }
