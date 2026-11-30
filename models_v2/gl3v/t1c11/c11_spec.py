"""T1 цикл 11 (HAR-J h = 22: альтернативная параметризация, функция потерь, калибровка; карточка `T1/C11/CARD.md`): идентификаторы, пути, sha кода и карточки, параметры ступеней."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
G = ROOT / "models_v2/gl3v"
DOCS = ROOT / "docs/otchety/gl3v/T1/C11"
CARD = DOCS / "CARD.md"
OUT = ROOT / "data/regen/gl3v/T1"
PFX, CYCLE, H = "T1-C11-", "11", 22
GOAL, FINAL_FULL, J1B_FULL = 0.900, 0.9137, 0.8921  # цель; FINAL (КЛ0) и J1b (КЛ0) full — FIX_h22.json, T1/C10/C10_FULL.md
DEV_END, LAST_YEAR = pd.Timestamp("2021-12-31"), 2025
SELECT = ("P3", "Q1", "D1", "L1")  # порядок простоты (карточка, разд. 2)
DIAG = ("D0", "JL")
CTRL = ("CL", "REF.KL6b") + tuple(f"CM-{v}" for v in SELECT) + tuple(f"CU-{v}" for v in SELECT)
KLS = ("KL1", "KL2", "KL3", "KL6", "KL6b")
ABL = {"D1": ("D0", "JL"), "P3": ("D0",), "Q1": ("J1b",), "L1": ("REF.KL6b",)}  # абляция: ниже М17 перечисленных рядов
Q_CLIP, N_I, N_GROUPS, MAXIT, TOL_IT = 0.99, 504, 3, 20, 1e-8
HL, RHO, MIN_PAIRS = 126, 0.02, 60
N_DRAWS, SEED, LAG_MARGIN, B_NI = 20, 20261230, 252, 2000
PLATEAU = {"P3": {"n1": {"n_i": 252}, "n2": {"n_i": 756}}, "Q1": {"n1": {"q": 0.98}, "n2": {"q": 0.995}}, "D1": {"n1": {"q": 0.98}, "n2": {"q": 0.995}}, "L1": {"n1": {"rho": 0.01}, "n2": {"rho": 0.04}}}
PARAMS = {"B0": (25, 0), "J1b": (21, 0), "D1": (22, 1), "P3": (21, 1), "G3": (7, 1), "Q1": (21, 2), "L1": (26, 3), "D0": (21, 0), "JL": (22, 1)}  # (оцениваемых, гиперпараметров)
NEST_TOL = {"J1b_vs_c10": 0.0, "D1_off_vs_D0": 0.0, "Q1_it0_vs_J1b": 0.0, "L1_off_vs_KL6b": 1e-12, "P3_inf_vs_D0": 1e-9, "G3_17_vs_J1b": 1e-9}  # допуск вложений, max |Δ ln F|
CODE_FILES = ("c11_spec.py", "c11_est.py", "c11_level.py", "c11_ctrl.py", "c11_tables.py", "c11_run.py", "c11_full.py")
EXT = ("t1/engine.py", "t1/feat.py", "t1/fit.py", "t1s/s_calc.py", "t1s2/s2_calc.py", "kal/evalu.py", "kal/pit.py", "kal/calc.py", "kal/spec.py", "common/data.py", "common/wf.py", "common/m17.py",
       "common/m17_table.py", "common/evalq.py", "stat/boot.py", "stat/core.py", "t1c8/c8_tables.py", "t1c9/c9_vars.py", "t1c10/c10_feat.py", "t1c10/c10_eng.py", "t1c10/c10_simp.py", "t1c10/c10_ctrl.py",
       "t1c10/c10_spec.py")


def kl_ids(name: str) -> list:
    return [f"{PFX}{name}.KL0"] + [f"{PFX}{name}.{v}" for v in KLS]


def dev_items() -> list:
    """Пары dev, регистрируемые до первого счёта: (id, h, роль)."""
    out = [(PFX + v, H, "select") for v in SELECT] + [(PFX + v, H, "diag") for v in DIAG] + [(PFX + c, H, "control") for c in CTRL]
    return out + [(i, H, "simplify") for i in kl_ids("G3")]


def plateau_items(accepted: list) -> list:
    return [(f"{PFX}{v}.{k}", H, "plateau") for v in accepted for k in PLATEAU[v]]


def full_id(name: str) -> str:
    return f"{PFX}F{name}"


def series_path(name: str, kl: str, window: str) -> Path:
    return OUT / f"T1c11.{name}.{kl}.{window}.h{H}.parquet"


def code_sha() -> str:
    d = Path(__file__).parent
    h = hashlib.sha256("".join(f"{n}:{(d / n).read_bytes().hex()}" for n in CODE_FILES if (d / n).exists()).encode())
    for n in EXT:
        h.update(f"{n}:".encode() + (G / n).read_bytes())
    return h.hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()
