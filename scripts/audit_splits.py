#!/usr/bin/env python3
"""Validate every project split before running any benchmark."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.protocol import audit_splits  # noqa: E402


if __name__ == "__main__":
    print(json.dumps(audit_splits(), indent=2))
