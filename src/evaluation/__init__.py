"""The evaluation every model and baseline goes through.

protocol.py  test cases, candidate and positive pairs, metrics, study-level averaging and the split audit
scores.py    saved candidate scores, reused by M5 and the analyses
"""

from .protocol import EvaluationCase, build_cases, evaluate_case, evaluate_cases, save_results

__all__ = ["EvaluationCase", "build_cases", "evaluate_case", "evaluate_cases", "save_results"]
