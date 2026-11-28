"""T1S (лист Р4-T1S, часть 1): лестница упрощения HAR-J h = 1, 5 (карточка `T1/S/S_CARD.md`): идентификаторы, пути, sha кода и карточки."""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
G = ROOT / "models_v2/gl3v"
DOCS = ROOT / "docs/otchety/gl3v/T1/S"
CARD = DOCS / "S_CARD.md"
OUT = ROOT / "data/regen/gl3v/T1"
PFX = "T1-S-"
CYCLE = "S"
HS = (1, 5)
GOALS = {1: 0.480, 5: 0.740}  # цели HAR-J (SVOD, FIX_h*.json)
EXACT = ("T1-FULL-FINAL", "KL1")  # точная версия — база правила (42), обе h
S0 = {1: "T1U.K6x0", 5: "T1-U5-K6x0"}  # текущая простая (KL1)
KINDS = {"S1": ("har3", "pool"), "S2": ("har3", "pool"), "S3": ("dm", "pool"), "S4": ("m", "pool")}  # ступень -> (регрессоры, неоднородность)
NSLOPE = {"har3": 3, "dm": 2, "m": 1}
ALL_VARS = ("KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")
COMMON = tuple(v for v in ALL_VARS if v != "KL4")  # одна общая калибровка (без потикерной КЛ4)
VARS = {"S1": ALL_VARS, "S2": COMMON, "S3": COMMON, "S4": COMMON}
LADDER = ("S1", "S2", "S3", "S4")
B_NI, SEED_NI = 2000, 2811  # как `stat.boot`
CALIB_PARAMS = {"KL0": 0, "KL4": 17}  # остальные КЛ — один параметр
CODE_FILES = ("s_spec.py", "s_calc.py", "s_tables.py", "s_run.py")  # файлы, меняющие числа (отчёт — нет)
# внешний расчётный код, от которого зависят числа: ряды, КЛ, оценка, правило (42)
EXT = ("t1/engine.py", "t1/feat.py", "t1/fit.py", "kal/calc.py", "kal/evalu.py", "common/data.py", "common/wf.py", "common/m17.py",
       "common/m17_table.py", "common/evalq.py", "stat/boot.py", "stat/core.py")


def code_sha() -> str:
    d = Path(__file__).parent
    h = hashlib.sha256("".join(f"{n}:{(d / n).read_bytes().hex()}" for n in CODE_FILES).encode())
    for n in EXT:
        h.update(f"{n}:".encode() + (G / n).read_bytes())
    return h.hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()


def series_path(cand: str, kl: str, window: str, h: int) -> Path:
    return OUT / f"T1s.{cand}.{kl}.{window}.h{h}.parquet"


def n_params(cand: str, kl: str) -> int:
    """Оцениваемые параметры: наклоны + свободные члены (17 у S0/FINAL) + параметры калибровки (43)."""
    kind, het = KINDS[cand]
    return NSLOPE[kind] + (1 if het == "pool" else 17) + CALIB_PARAMS.get(kl, 1)
