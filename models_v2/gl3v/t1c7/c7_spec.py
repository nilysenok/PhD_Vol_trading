"""T1 цикл 7 (h = 22): ограниченный МНК — идентификаторы, пути, sha кода и карточки (карточка `T1/C7/C7_CARD.md`)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
G = ROOT / "models_v2/gl3v"
DOCS = ROOT / "docs/otchety/gl3v/T1/C7"
CARD = DOCS / "C7_CARD.md"
OUT = ROOT / "data/regen/gl3v/T1"
PFX = "T1-C7-"
CYCLE = "7"
H = 22
GOAL = 0.900
S_OF = {"R1": 1.00, "R2": 0.75, "R3": 0.50}  # сумма наклонов ln RV (d + w + m): точки сетки, объявлены до счёта
VARIANTS = tuple(S_OF)  # порядок простоты R1 < R2 < R3
N_DRAWS, SEED, LAG_MARGIN = 20, 20261202, 252
ITEMS = {v: "select" for v in VARIANTS} | {"CL": "control"} | {f"CU-{v}": "control" for v in VARIANTS}
DEV_END = pd.Timestamp("2021-12-31")
LAST_YEAR = 2025  # шаг 2026 не считается: данные ≥ 2026 в расчёт шагов не входят (цели строк конца 2025 — как во всех таблицах М17)
CODE_FILES = ("c7_spec.py", "c7_calc.py", "c7_tables.py", "c7_run.py")
EXT = ("t1/engine.py", "t1/feat.py", "t1/fit.py", "t1s/s_calc.py", "t1c6/c6_calc.py", "kal/evalu.py", "common/data.py", "common/wf.py", "common/m17.py",
       "common/m17_table.py", "common/evalq.py", "stat/core.py")


def code_sha() -> str:
    d = Path(__file__).parent
    h = hashlib.sha256("".join(f"{n}:{(d / n).read_bytes().hex()}" for n in CODE_FILES).encode())
    for n in EXT:
        h.update(f"{n}:".encode() + (G / n).read_bytes())
    return h.hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()


def series_path(name: str, window: str) -> Path:
    return OUT / f"T1c7.{name}.{window}.h{H}.parquet"
