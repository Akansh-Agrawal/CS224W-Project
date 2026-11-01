"""Shared split validation and evaluation utilities for all project models."""

from .protocol import EvaluationCase, build_cases, evaluate_case, evaluate_cases, save_results

__all__ = ["EvaluationCase", "build_cases", "evaluate_case", "evaluate_cases", "save_results"]
