"""UPR9 (лист Р9-UPR9, Ж-324 п. 11): следующий цикл XGBoost поверх UPR8. Состав ступеней, базы, идентификаторы, пути, sha кода и карточки.

Основа — текущая простая по (134): XGBoost h1 `UPR8.XG1.I120` (120 входов, глубина 4), XGBoost h22 `UPR8.XG22.L6` (6 листьев, глубина 3). Правило решения, пороги, окна и меры сложности — те же, что в UPR8
(константы импортируются из `upr8.spec`, не копируются: тест сверяет). Новая ось, не проверявшаяся в UPR8 и не закрытая прежними циклами, — глубина XGBoost h1 поверх I120 (D3 → D2, до первого не прошедшего (50)).
Остальные оси из задания листа закрыты прежними результатами (инвентарь в карточке и отчёте; числа читаются из файлов решений) и не пересчитываются: «не повторять без новых оснований».
"""
from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

from models_v2.gl3v.upr8 import spec as S8

ROOT, G = S8.ROOT, S8.G
DOCS = ROOT / "docs/otchety/gl3v/UPR9"
OUT = ROOT / "data/regen/gl3v/UPR9"
CARD = DOCS / "UPR9_CARD.md"
PFX, CYCLE, TEAM = "UPR9", "UPR9", "UPR"
SEEDS, DEV_YEARS, ADD_YEARS = S8.SEEDS, S8.DEV_YEARS, S8.ADD_YEARS
LIM_PCT, MIN_TICKERS, MIN_YEARS, CRISIS, GATE_WINDOW = S8.LIM_PCT, S8.MIN_TICKERS, S8.MIN_YEARS, S8.CRISIS, S8.GATE_WINDOW
MIN_CUT_PCT, GROW_TOL_PCT = S8.MIN_CUT_PCT, S8.GROW_TOL_PCT

CELLS = {"XG1": ("xgb", 1)}  # клетки со счётом; XG22 и XG5 — только инвентарь и справочная строка (см. `lad.ref_rows`)
BASE_ID = {"XG1": "UPR8.XG1.I120", "XG22": "UPR8.XG22.L6"}  # текущая простая по (134)
BASE = {"XG1": replace(S8.BASE["XG1"], topk=120)}  # I120: 120 входов по total_gain якоря, глубина 4, 120 деревьев без ES, 3 зерна
BASE22 = replace(S8.BASE["XG22"], leaves=6)  # L6: только для справочной строки
CAND = {"XG1": {"D3": ("DEPTH", "глубина 3 вместо 4 (отбор 120 входов выполняет модель той же глубины)", {"depth": 3}),
                "D2": ("DEPTH", "глубина 2", {"depth": 2})}}
DIMS = {"XG1": ("DEPTH",)}
REF22 = ("T2S5.D2", ROOT / "data/regen/gl3v/T2", "T2S5.D2_h22_dev_s{s}.parquet")  # справочный ряд прежнего цикла (не регистрируется, не пересчитывается)

CODE_FILES = ("spec.py", "evalr.py", "lad.py", "run.py")
EXT = S8.EXT + ("upr8/gbm.py", "upr8/evalr.py", "upr8/lad.py", "upr8/spec.py", "upr8/harj.py")


def cell_h(cell: str) -> int:
    return {"XG1": 1, "XG22": 22}[cell]


def rid(cell: str, k: str) -> str:
    return f"{PFX}.{cell}.{k}"


def ladder(cell: str, dim: str) -> list:
    return [k for k, v in CAND[cell].items() if v[0] == dim]


def cfg_of(cell: str, k: str):
    return replace(BASE[cell], **CAND[cell][k][2])


def series_path(cell: str, k: str, stage: str, seed: int) -> Path:
    return OUT / f"{PFX}.{cell}.{k}_{stage}_s{seed}.parquet"


def base_series_paths(cell: str, stage: str) -> list:
    """Ряды текущей простой, посчитанные в UPR8 (dev | add), по зёрнам."""
    return [S8.series_path(cell, BASE_ID[cell].split(".")[-1], stage, s) for s in SEEDS]


def code_sha() -> str:
    d = Path(__file__).parent
    h = hashlib.sha256("".join(f"{n}:{(d / n).read_bytes().hex()}" for n in CODE_FILES if (d / n).exists()).encode())
    for n in EXT:
        h.update(f"{n}:".encode() + (G / n).read_bytes())
    return h.hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()
