# src/orchestrator/orchestrator.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, Optional

from src.methods.pso import PSO
from src.methods.ga_continuous import GAContinuous
from src.methods.aco_tsp import ACO
from src.methods.ga_tsp import GATSP
from src.methods.mlp_sklearn import MLPMethod, PerceptronMethod
from src.methods.som_kohonen import SOM
from src.methods.hopfield_tsp import HopfieldTSP
from src.methods.fuzzy_controller import FuzzyController
from src.methods.gp_symbolic_demo import GPSymbolicDemo
from src.methods.base import RunResult


@dataclass
class OrchestratorOutput:
    llm_decision: Dict[str, Any]
    run_result: RunResult
    interpretation: str
    recommendations: Dict[str, Any]


class Orchestrator:
    def __init__(self, llm):
        self.llm = llm
        self.methods = {
            "PSO": PSO(),
            "GA_CONT": GAContinuous(),
            "GA_TSP": GATSP(),
            "ACO": ACO(),
            "MLP": MLPMethod(),
            "Perceptron": PerceptronMethod(),
            "Kohonen_SOM": SOM(),
            "Hopfield": HopfieldTSP(),
            "FuzzyController": FuzzyController(),
            "GP": GPSymbolicDemo(),
        }

    def _resolve_method(self, problem_desc: Dict[str, Any], selected: str):
        if selected == "GA":
            if problem_desc.get("problem_type") == "optimization" and problem_desc.get("subtype") == "combinatorial":
                return self.methods["GA_TSP"]
            if problem_desc.get("problem_type") == "optimization" and problem_desc.get("subtype") == "continuous":
                return self.methods["GA_CONT"]
            return self.methods["GA_CONT"]
        return self.methods[selected]

    def _fill_defaults(self, selected: str, params: Dict[str, Any]) -> Dict[str, Any]:
        # make sure required params exist so methods don't crash
        if selected == "PSO":
            params.setdefault("n_particles", 60)
            params.setdefault("max_iterations", 300)
            params.setdefault("w", 0.7)
            params.setdefault("c1", 1.5)
            params.setdefault("c2", 1.5)

        elif selected == "ACO":
            params.setdefault("n_ants", 40)
            params.setdefault("max_iterations", 200)
            params.setdefault("alpha", 1.0)
            params.setdefault("beta", 2.5)
            params.setdefault("evaporation_rate", 0.5)
            params.setdefault("local_search", True)

        elif selected == "MLP":
            params.setdefault("hidden_layers", [64, 32])
            params.setdefault("activation", "relu")
            params.setdefault("learning_rate", 0.001)
            params.setdefault("max_epochs", 300)
            params.setdefault("batch_size", 32)

        elif selected == "Kohonen_SOM":
            ms = params.get("map_size", [10, 10])
            if isinstance(ms, int):
                ms = [ms, ms]
            elif isinstance(ms, tuple):
                ms = list(ms)
            if not (isinstance(ms, list) and len(ms) == 2):
                ms = [10, 10]
            params["map_size"] = ms

            params.setdefault("learning_rate_initial", 0.5)
            params.setdefault("learning_rate_final", 0.01)
            params.setdefault("neighborhood_initial", 5.0)
            params.setdefault("max_epochs", 500)

        elif selected == "GA":
            params.setdefault("population_size", 100)
            params.setdefault("generations", 200)
            params.setdefault("crossover_rate", 0.8)
            params.setdefault("mutation_rate", 0.1)

        return params

    def run(self, problem, seed: Optional[int] = 42) -> OrchestratorOutput:
        desc = problem.describe()

        decision = self.llm.decide(desc)
        selected = decision.get("selected_method", "GA")
        params = dict(decision.get("parameters", {}) or {})
        params["seed"] = seed

        params = self._fill_defaults(selected, params)

        method = self._resolve_method(desc, selected)
        result = method.run(problem, params)

        interpretation = self._interpret(problem, decision, result)
        recommendations = self._recommend(problem, decision, result)

        return OrchestratorOutput(
            llm_decision=decision,
            run_result=result,
            interpretation=interpretation,
            recommendations=recommendations,
        )

    def _interpret(self, problem, decision, result: RunResult) -> str:
        ptype = problem.spec.problem_type
        if ptype == "optimization":
            return f"{result.method_name} achieved best fitness {result.best_fitness:.6f} in {result.computation_time:.2f}s."
        if ptype == "classification":
            acc = result.metrics.get("accuracy", None)
            return f"{result.method_name} achieved accuracy {acc:.4f}."
        if ptype == "clustering":
            return f"{result.method_name} finished; returned labels for {len(result.best_solution)} samples."
        return "Done."

    def _recommend(self, problem, decision, result: RunResult) -> Dict[str, Any]:
        rec = {"try": []}
        if decision.get("selected_method") == "PSO":
            rec["try"].append({"param": "n_particles", "change": "+20"})
            rec["try"].append({"param": "max_iterations", "change": "+200"})
        if decision.get("selected_method") == "ACO":
            rec["try"].append({"param": "beta", "change": "+0.5"})
            rec["try"].append({"param": "max_iterations", "change": "+200"})
        if decision.get("selected_method") == "MLP":
            rec["try"].append({"param": "hidden_layers", "change": "e.g. [128,64,32]"})
        return rec