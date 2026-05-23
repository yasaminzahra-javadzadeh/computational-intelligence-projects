# mock_llm
from __future__ import annotations
from typing import Dict, Any

class MockLLM:
    def decide(self, problem_desc: Dict[str, Any]) -> Dict[str, Any]:
        ptype = problem_desc["problem_type"]
        subtype = problem_desc["subtype"]

        if ptype == "optimization" and subtype == "combinatorial":
            return {
                "problem_type": "combinatorial_optimization",
                "selected_method": "ACO",
                "reasoning": "ACO is naturally suited for TSP-like routing problems.",
                "parameters": {
                    "n_ants": 40,
                    "max_iterations": 200,
                    "alpha": 1.0,
                    "beta": 2.5,
                    "evaporation_rate": 0.5,
                    "local_search": True
                },
                "backup_method": "GA",
                "confidence": 0.85
            }

        if ptype == "optimization" and subtype == "continuous":
            return {
                "problem_type": "continuous_optimization",
                "selected_method": "PSO",
                "reasoning": "PSO is strong for continuous multimodal optimization.",
                "parameters": {
                    "n_particles": 60,
                    "max_iterations": 300,
                    "w": 0.7,
                    "c1": 1.5,
                    "c2": 1.5
                },
                "backup_method": "GA",
                "confidence": 0.8
            }

        if ptype == "classification":
            return {
                "problem_type": "classification",
                "selected_method": "MLP",
                "reasoning": "MLP can model non-linear decision boundaries.",
                "parameters": {
                    "hidden_layers": [64, 32],
                    "activation": "relu",
                    "learning_rate": 0.001,
                    "max_epochs": 300,
                    "batch_size": 32
                },
                "backup_method": "Perceptron",
                "confidence": 0.8
            }

        if ptype == "clustering":
            return {
                "problem_type": "clustering",
                "selected_method": "Kohonen_SOM",
                "reasoning": "SOM is suitable for discovering structure in unlabeled data.",
                "parameters": {
                    "map_size": (10, 10),
                    "learning_rate_initial": 0.5,
                    "learning_rate_final": 0.01,
                    "neighborhood_initial": 5.0,
                    "max_epochs": 500
                },
                "backup_method": None,
                "confidence": 0.75
            }

        return {
            "problem_type": "unknown",
            "selected_method": "GA",
            "reasoning": "Fallback method.",
            "parameters": {"population_size": 100, "generations": 200, "crossover_rate": 0.8, "mutation_rate": 0.1},
            "backup_method": None,
            "confidence": 0.5
        }
