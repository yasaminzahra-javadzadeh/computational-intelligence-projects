# src/orchestrator/groq_llm.py
from __future__ import annotations
from typing import Dict, Any
import os
import json
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class GroqLLM:
    def __init__(self, model: str = "llama-3.1-8b-instant", temperature: float = 0.0):
        self.api_key = os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is not set")

        self.model = model
        self.temperature = temperature
        self.url = "https://api.groq.com/openai/v1/chat/completions"

        self.session = requests.Session()
        retries = Retry(
            total=4,
            connect=4,
            read=4,
            backoff_factor=0.8,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["POST"],
            raise_on_status=False,
        )
        self.session.mount("https://", HTTPAdapter(max_retries=retries))

    def _extract_first_json(self, text: str) -> Dict[str, Any]:
        text = (text or "").strip()
        i = text.find("{")
        if i == -1:
            raise ValueError(f"No JSON found in:\n{text}")
        decoder = json.JSONDecoder()
        obj, _ = decoder.raw_decode(text[i:])
        if not isinstance(obj, dict):
            raise ValueError(f"Groq JSON is not an object:\n{text}")
        return obj

    def _fallback_decide(self, problem_desc: Dict[str, Any], error: str = "") -> Dict[str, Any]:
        ptype = problem_desc.get("problem_type")
        subtype = problem_desc.get("subtype")

        if ptype == "optimization" and subtype == "continuous":
            return {
                "problem_type": "continuous_optimization",
                "selected_method": "PSO",
                "reasoning": f"Fallback used because Groq request failed: {error[:160]}",
                "parameters": {"n_particles": 60, "max_iterations": 300, "w": 0.7, "c1": 1.5, "c2": 1.5},
                "backup_method": "GA",
                "confidence": 0.55,
            }

        if ptype == "optimization" and subtype == "combinatorial":
            return {
                "problem_type": "combinatorial_optimization",
                "selected_method": "ACO",
                "reasoning": f"Fallback used because Groq request failed: {error[:160]}",
                "parameters": {"n_ants": 40, "max_iterations": 200, "alpha": 1.0, "beta": 2.5, "evaporation_rate": 0.5, "local_search": True},
                "backup_method": "GA",
                "confidence": 0.55,
            }

        if ptype == "classification":
            return {
                "problem_type": "classification",
                "selected_method": "MLP",
                "reasoning": f"Fallback used because Groq request failed: {error[:160]}",
                "parameters": {"hidden_layers": [64, 32], "activation": "relu", "learning_rate": 0.001, "max_epochs": 300, "batch_size": 32},
                "backup_method": "Perceptron",
                "confidence": 0.55,
            }

        if ptype == "clustering":
            return {
                "problem_type": "clustering",
                "selected_method": "Kohonen_SOM",
                "reasoning": f"Fallback used because Groq request failed: {error[:160]}",
                "parameters": {"map_size": [10, 10], "learning_rate_initial": 0.5, "learning_rate_final": 0.01, "neighborhood_initial": 5.0, "max_epochs": 500},
                "backup_method": None,
                "confidence": 0.55,
            }

        return {
            "problem_type": "unknown",
            "selected_method": "GA",
            "reasoning": f"Fallback used because Groq request failed: {error[:160]}",
            "parameters": {"population_size": 100, "generations": 200, "crossover_rate": 0.8, "mutation_rate": 0.1},
            "backup_method": None,
            "confidence": 0.5,
        }

    def decide(self, problem_desc: Dict[str, Any]) -> Dict[str, Any]:
        system = """
You are an LLM orchestrator for Computational Intelligence methods.

Return ONLY valid JSON (no markdown, no extra text) with EXACT keys:
{
  "problem_type": string,
  "selected_method": string,
  "reasoning": string,
  "parameters": object,
  "backup_method": string|null,
  "confidence": number
}

Allowed selected_method: PSO, ACO, MLP, Perceptron, Kohonen_SOM, GA

IMPORTANT:
- "parameters" MUST contain algorithm hyperparameters ONLY.
- optimization + continuous -> PSO (backup GA)
- optimization + combinatorial -> ACO (backup GA)
- classification -> MLP (backup Perceptron)
- clustering -> Kohonen_SOM (backup null)

Hyperparameter requirements:
PSO: n_particles, max_iterations, w, c1, c2
ACO: n_ants, max_iterations, alpha, beta, evaporation_rate, local_search
MLP: hidden_layers, activation, learning_rate, max_epochs, batch_size
Kohonen_SOM: map_size (list of 2 ints), learning_rate_initial, learning_rate_final, neighborhood_initial, max_epochs
Perceptron: parameters can be {}
""".strip()

        user = f"Problem JSON:\n{json.dumps(problem_desc, ensure_ascii=False)}"
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": self.temperature,
            "max_tokens": 400,
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

        try:
            r = self.session.post(self.url, headers=headers, json=payload, timeout=60)
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
            data = self._extract_first_json(content)
        except Exception as e:
            return self._fallback_decide(problem_desc, error=str(e))

        # normalize keys
        data.setdefault("problem_type", problem_desc.get("problem_type", "unknown"))
        data.setdefault("selected_method", "GA")
        data.setdefault("reasoning", "")
        data.setdefault("parameters", {})
        data.setdefault("backup_method", None)
        data.setdefault("confidence", 0.7)
        return data