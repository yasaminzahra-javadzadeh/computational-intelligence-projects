from __future__ import annotations
from typing import Dict, Any, Optional
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import Perceptron
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from .base import CIMethod, RunResult, timed_run, ProgressCallback
from src.problems.base import ClassificationProblem

class PerceptronMethod(CIMethod):
    name = "Perceptron"

    @timed_run
    def run(self, problem: ClassificationProblem, params: Dict[str, Any], callback: Optional[ProgressCallback] = None) -> RunResult:
        X, y = problem.X, problem.y
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=params.get("seed", 42), stratify=y)
        clf = Perceptron(max_iter=int(params.get("max_epochs", 200)), eta0=float(params.get("learning_rate", 0.01)))
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)
        proba = None
        # Perceptron doesn't always provide predict_proba
        acc = accuracy_score(yte, pred)
        prec = precision_score(yte, pred, zero_division=0)
        rec = recall_score(yte, pred, zero_division=0)
        f1 = f1_score(yte, pred, zero_division=0)
        cm = confusion_matrix(yte, pred).tolist()
        return RunResult(
            method_name=self.name,
            best_solution={"model": "Perceptron"},
            best_fitness=float(acc),
            metrics={"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "confusion_matrix": cm},
            iterations_completed=int(params.get("max_epochs", 200)),
        )

class MLPMethod(CIMethod):
    name = "MLP"

    @timed_run
    def run(self, problem: ClassificationProblem, params: Dict[str, Any], callback: Optional[ProgressCallback] = None) -> RunResult:
        X, y = problem.X, problem.y
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=params.get("seed", 42), stratify=y)

        hidden = params.get("hidden_layers", [64, 32])
        clf = MLPClassifier(
            hidden_layer_sizes=tuple(hidden),
            activation=str(params.get("activation", "relu")),
            learning_rate_init=float(params.get("learning_rate", 0.001)),
            max_iter=int(params.get("max_epochs", 300)),
            batch_size=int(params.get("batch_size", 32)),
            random_state=params.get("seed", 42)
        )
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)
        proba = clf.predict_proba(Xte)[:, 1] if hasattr(clf, "predict_proba") else None

        acc = accuracy_score(yte, pred)
        prec = precision_score(yte, pred, zero_division=0)
        rec = recall_score(yte, pred, zero_division=0)
        f1 = f1_score(yte, pred, zero_division=0)
        auc = roc_auc_score(yte, proba) if proba is not None else None
        cm = confusion_matrix(yte, pred).tolist()

        metrics = {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "confusion_matrix": cm}
        if auc is not None:
            metrics["auc_roc"] = float(auc)

        return RunResult(
            method_name=self.name,
            best_solution={"model": "MLP", "hidden_layers": hidden},
            best_fitness=float(acc),
            metrics=metrics,
            iterations_completed=int(params.get("max_epochs", 300)),
        )
