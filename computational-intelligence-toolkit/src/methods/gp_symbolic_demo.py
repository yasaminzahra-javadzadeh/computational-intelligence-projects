from __future__ import annotations
from typing import Dict, Any, Optional, Callable
import numpy as np
from .base import CIMethod, RunResult, timed_run, ProgressCallback
from src.problems.base import ContinuousFunctionProblem

OPS = ["+", "-", "*"]
def safe_op(op, a, b):
    if op == "+": return a + b
    if op == "-": return a - b
    if op == "*": return a * b
    raise ValueError(op)

class GPSymbolicDemo(CIMethod):
    name = "GP"

    @timed_run
    def run(self, problem: ContinuousFunctionProblem, params: Dict[str, Any], callback: Optional[ProgressCallback] = None) -> RunResult:
        # Tiny GP that evolves a simple expression form: (((x0 op c) op x1) op c2)...
        rng = np.random.default_rng(params.get("seed", None))
        pop_size = int(params.get("population_size", 50))
        gens = int(params.get("generations", 30))
        dim = problem.dim
        lo, hi = problem.bounds

        def rand_expr():
            ops = rng.choice(OPS, size=dim)
            consts = rng.uniform(-2, 2, size=dim)
            return {"ops": ops.tolist(), "consts": consts.tolist()}

        def eval_expr(expr, x):
            val = x[0]
            for i in range(dim):
                op = expr["ops"][i]
                c = expr["consts"][i]
                val = safe_op(op, val, c)
            return float(val)

        # fitness: use expr output as proposal -> build vector with same value (toy)
        def fitness(expr):
            x = rng.uniform(lo, hi, size=dim)
            v = eval_expr(expr, x)
            xx = np.clip(np.full(dim, v), lo, hi)
            return problem.evaluate(xx)

        pop = [rand_expr() for _ in range(pop_size)]
        fit = np.array([fitness(e) for e in pop])

        best_i = int(np.argmin(fit))
        best_e, best_f = pop[best_i], float(fit[best_i])
        history = [best_f]

        for g in range(1, gens+1):
            new_pop = []
            while len(new_pop) < pop_size:
                i1, i2 = rng.integers(0, pop_size, size=2)
                parent = pop[i1] if fit[i1] < fit[i2] else pop[i2]
                child = {"ops": parent["ops"][:], "consts": parent["consts"][:]}

                # mutation
                if rng.random() < float(params.get("mutation_rate", 0.2)):
                    k = int(rng.integers(0, dim))
                    child["ops"][k] = str(rng.choice(OPS))
                if rng.random() < float(params.get("mutation_rate", 0.2)):
                    k = int(rng.integers(0, dim))
                    child["consts"][k] = float(child["consts"][k] + rng.normal(0, 0.5))

                new_pop.append(child)

            pop = new_pop
            fit = np.array([fitness(e) for e in pop])
            best_i = int(np.argmin(fit))
            if float(fit[best_i]) < best_f:
                best_f = float(fit[best_i])
                best_e = pop[best_i]
            history.append(best_f)

            if callback and g % max(1, gens//10) == 0:
                callback(g, {"best_fitness": best_f})

        return RunResult(
            method_name=self.name,
            best_solution=best_e,
            best_fitness=best_f,
            convergence_history=history,
            iterations_completed=gens,
            metrics={"note": "toy GP demo"}
        )
