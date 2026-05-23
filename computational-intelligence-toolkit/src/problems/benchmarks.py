from __future__ import annotations
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from src.problems.base import ContinuousFunctionProblem, TSPProblem, ClassificationProblem, ClusteringProblem

# ---- benchmark functions ----
def rastrigin(x: np.ndarray) -> float:
    n = len(x)
    return 10*n + float(np.sum(x**2 - 10*np.cos(2*np.pi*x)))

def ackley(x: np.ndarray) -> float:
    n = len(x)
    a = 20
    b = 0.2
    c = 2*np.pi
    s1 = np.sum(x**2)
    s2 = np.sum(np.cos(c*x))
    return float(-a*np.exp(-b*np.sqrt(s1/n)) - np.exp(s2/n) + a + np.e)

def rosenbrock(x: np.ndarray) -> float:
    return float(np.sum(100*(x[1:] - x[:-1]**2)**2 + (1-x[:-1])**2))

def sphere(x: np.ndarray) -> float:
    return float(np.sum(x**2))

def make_function_problem(name="rastrigin", dim=10):
    f = {"rastrigin": rastrigin, "ackley": ackley, "rosenbrock": rosenbrock, "sphere": sphere}[name]
    bounds = (-5.12, 5.12) if name in ["rastrigin", "sphere"] else (-5.0, 5.0)
    if name == "rosenbrock":
        bounds = (-5.0, 10.0)
    return ContinuousFunctionProblem(f, bounds=bounds, dim=dim, name=name)

def make_random_tsp(n=30, seed=1):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 1, size=(n, 2))
    D = np.sqrt(((pts[:, None, :] - pts[None, :, :])**2).sum(axis=2))
    return TSPProblem(D, name=f"RandomTSP{n}")

def make_synthetic_classification(seed=42):
    rng = np.random.default_rng(seed)
    # "Titanic-like" synthetic: 8 features, binary
    X = rng.normal(0, 1, size=(1000, 8))
    w = rng.normal(0, 1, size=(8,))
    logits = X @ w
    y = (logits > np.median(logits)).astype(int)
    X = StandardScaler().fit_transform(X)
    return ClassificationProblem(X, y, name="TitanicLike")

def make_clustering(seed=42):
    X, _ = make_blobs(n_samples=500, n_features=5, centers=5, cluster_std=1.0, random_state=seed)
    X = StandardScaler().fit_transform(X)
    return ClusteringProblem(X, name="SyntheticBlobs")
