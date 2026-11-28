"""T1 цикл 6 (h = 22): идентификаторы, пути, sha кода и карточки, регистрация (карточка `T1/C6/C6_CARD.md`)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from . import c6_calc as C

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs/otchety/gl3v/T1/C6"
CARD = DOCS / "C6_CARD.md"
OUT = ROOT / "data/regen/gl3v/T1"
KAL_DOC = ROOT / "docs/otchety/gl3v/KAL"
PFX = "T1-C6-"
CYCLE = "6"
H = 22
SERIES_KEY = "t1_final"
DEV_END = pd.Timestamp("2021-12-31")
FULL_END = pd.Timestamp("2025-12-31")
GOAL = 0.900
ITEMS = {v: "select" for v in C.VARIANTS} | {"CL": "control"} | {f"CS-{v}": "control" for v in C.VARIANTS}
CODE_FILES = ("c6_calc.py", "c6_spec.py", "c6_tables.py", "c6_run.py")  # файлы, меняющие числа (отчёт — нет)


def code_sha() -> str:
    d = Path(__file__).parent
    return hashlib.sha256("".join(f"{n}:{(d / n).read_bytes().hex()}" for n in CODE_FILES).encode()).hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()


def series_path(name: str, window: str) -> Path:
    return OUT / f"T1c6.{name}.{window}.h{H}.parquet"
