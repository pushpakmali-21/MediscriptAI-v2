#!/usr/bin/env python3
"""Nightly retention purge CLI for expired documents, chat history, and tokens."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "services" / "backend-api"))

from app.retention import main

if __name__ == "__main__":
    main()
