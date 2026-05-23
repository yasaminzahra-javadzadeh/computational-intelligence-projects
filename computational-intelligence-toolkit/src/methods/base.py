from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, List
import time

ProgressCallback = Callable[[int, Dict[str, Any]], None]

@dataclass
class RunResult:
    method_name: str
    best_solution: Any
    best_fitness: float
    metrics: Dict[str, Any] = field(default_factory=dict)
    convergence_history: List[float] = field(default_factory=list)
    computation_time: float = 0.0
    iterations_completed: int = 0

class CIMethod:
    name: str = "CIMethod"

    def validate_params(self, params: Dict[str, Any]) -> None:
        return

    def run(
        self,
        problem: Any,
        params: Dict[str, Any],
        callback: Optional[ProgressCallback] = None
    ) -> RunResult:
        raise NotImplementedError

def timed_run(fn):
    def wrapper(*args, **kwargs):
        t0 = time.time()
        res: RunResult = fn(*args, **kwargs)
        res.computation_time = time.time() - t0
        return res
    return wrapper
