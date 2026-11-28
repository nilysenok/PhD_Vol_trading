"""T1 цикл 8 (h = 22, лист Р5-HJ22): идентификаторы, пути, sha кода и карточки (карточка `T1/C8/C8_CARD.md`)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
G = ROOT / "models_v2/gl3v"
DOCS = ROOT / "docs/otchety/gl3v/T1/C8"
CARD = DOCS / "C8_CARD.md"
OUT = ROOT / "data/regen/gl3v/T1"
PFX = "T1-C8-"
CYCLE = "8"
H = 22
GOAL, FINAL_FULL = 0.900, 0.9137
# Ступень (а): множитель по закрытым парам с t⁺ в последних A_W сессиях (ряд B0 не переобучается), e = ln(y/F):
# A1 — exp(σ̂²/2) (σ̂² — дисперсия e, ddof = 1), A2 — exp(m̂ + σ̂²/2) (среднее и дисперсия e: среднее логнормального отношения y/F)
A_KIND = {"A1": "var", "A2": "meanvar"}
A_W = 252
# Ступени (б), (в), (г): добавленные регрессоры HAR-J (окна — строки бумаги, кончаются днём d): долгая память, режим по прошлому максимуму
EXTRA = {"V1": ("q66",), "V2": ("q66", "s126"), "B1": ("rmax126",), "G1": ("q66", "s126")}
WINDOW_YEARS = {"G1": 4}  # скользящее окно обучения, лет (только в связке с V2)
VARIANTS = ("A1", "A2", "V1", "B1", "V2", "G1")  # порядок простоты: число оцениваемых величин 1, 1, 1, 1, 2, 2 + окно
MIN_PAIRS = 60
N_DRAWS, SEED, LAG_MARGIN = 20, 20261203, 252
ITEMS = {v: "select" for v in VARIANTS} | {"CL": "control"} | {f"CU-{v}": "control" for v in VARIANTS}
DEV_END = pd.Timestamp("2021-12-31")
LAST_YEAR = 2025
CODE_FILES = ("c8_spec.py", "c8_calc.py", "c8_level.py", "c8_tables.py", "c8_run.py")
EXT = ("t1/engine.py", "t1/feat.py", "t1/fit.py", "t1s/s_calc.py", "kal/evalu.py", "kal/pit.py", "common/data.py", "common/wf.py", "common/m17.py",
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
    return OUT / f"T1c8.{name}.{window}.h{H}.parquet"
