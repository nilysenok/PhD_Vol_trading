"""T1 цикл 9 (h = 22): итерированный прогноз HAR-J из модели h1 (карточка `T1/C9/C9_CARD.md`): идентификаторы, пути, sha кода и карточки."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
G = ROOT / "models_v2/gl3v"
DOCS = ROOT / "docs/otchety/gl3v/T1/C9"
CARD = DOCS / "C9_CARD.md"
OUT = ROOT / "data/regen/gl3v/T1"
PFX = "T1-C9-"
CYCLE = "9"
H = 22
GOAL, FINAL_FULL = 0.900, 0.9137
STEPS = 22  # шагов рекурсии = сессий своей бумаги до цели h22
JUMP_W = 252  # окно PIT-среднего регрессоров скачков, строк бумаги, кончающихся днём d
DELTA_W, DELTA_MIN = 252, 60  # CM: окно среднего δ и минимум дат (меньше — δ̄ = 0)
WEIGHT = 0.5  # I2: ln F = ½·ln F_B0 + ½·ln F_I1 (объявлен, не подбирается)
FINAL_CFG = {"timing": "d0", "het": "fe"}  # FINAL (К1 + К5a), jump k0, режим diss — как B0 цикла 8
FINAL_H1 = OUT / "T1-FULL-FINAL_h1.parquet"
VARIANTS = ("I1", "I2")  # порядок простоты
N_DRAWS, SEED, LAG_MARGIN = 20, 20261209, 252
ITEMS = {"I1": "select", "I2": "select", "CL": "control"} | {f"CM-{v}": "control" for v in VARIANTS} | {f"CU-{v}": "control" for v in VARIANTS}
HARC_ITEMS = {"HARC22-D": "dev", "HARC22-F": "full"}  # справочная строка (81), не в зачёт цели HAR-J
LAST_YEAR = 2025
DEV_END = pd.Timestamp("2021-12-31")
CODE_FILES = ("c9_spec.py", "c9_iter.py", "c9_vars.py", "c9_tables.py", "c9_decide.py", "c9_harc.py", "c9_run.py")
EXT = ("t1/engine.py", "t1/feat.py", "t1/fit.py", "t1s/s_calc.py", "kal/evalu.py", "kal/pit.py", "kal/calc.py", "kal/spec.py", "common/data.py", "common/wf.py",
       "common/m17.py", "common/m17_table.py", "common/evalq.py", "stat/core.py", "t1c8/c8_tables.py", "t1c8/c8_calc.py", "t1c3b/cb_engine.py", "t1c3b/cb_feat.py",
       "t1c3b/cb_spec.py")


def code_sha() -> str:
    d = Path(__file__).parent
    h = hashlib.sha256("".join(f"{n}:{(d / n).read_bytes().hex()}" for n in CODE_FILES).encode())
    for n in EXT:
        h.update(f"{n}:".encode() + (G / n).read_bytes())
    return h.hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()


def series_path(name: str, window: str) -> Path:
    return OUT / f"T1c9.{name}.{window}.h{H}.parquet"
