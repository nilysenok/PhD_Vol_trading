"""UPR10 (лист Р10-UPR10, Ж-324 п. 11): минимально достаточные спецификации LightGBM h1 и h22 («сначала точность» исчерпана, C15). Протокол — серия UPR8 без отступлений.

Клетки: LG1 (база `T3c5.RG4f` = RG4 + K1p цикла 2, рекомендованная `T3c5.F2f` — геометрическое среднее её зёрен), LG22 (база `T3c3.NOES` — LightGBM без ES, n = n_json, рекомендованная `T3c3.F3`).
Точная версия = рекомендованная = база решений. Карточка до счёта — `docs/otchety/gl3v/UPR10/UPR10_CARD.md`. Выбор — только dev (t⁺ ≤ 31.12.2021); full и 2022–2025 — просмотр выбранной ступени.
Ступень — «изменения поверх базы клетки». КЛ базы не трогается (Ж-323): у LG1 K1p внутри ряда по собственным ES-остаткам кандидата, у LG22 КЛ0. Закрытые модули импортируются, не правятся.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from . import gbm

ROOT = Path(__file__).resolve().parents[3]
G = ROOT / "models_v2/gl3v"
DOCS = ROOT / "docs/otchety/gl3v/UPR10"
OUT = ROOT / "data/regen/gl3v/UPR10"
CARD = DOCS / "UPR10_CARD.md"
PFX, CYCLE, TEAM = "UPR10", "UPR10", "UPR"
SEEDS = (42, 43, 44)
DEV_YEARS, ADD_YEARS = tuple(range(2017, 2022)), tuple(range(2022, 2026))
LIM_PCT = 1.0  # граница (42б) и порог устойчивости
MIN_TICKERS, MIN_YEARS = 14, 4
CRISIS = {"2020-02…04": ("2020-02-01", "2020-04-30"), "2022-02…03": ("2022-02-01", "2022-03-31")}
GATE_WINDOW = "2020-02…04"
MIN_CUT_PCT = 10.0
GROW_TOL_PCT = 2.0

CELLS = {"LG1": ("lgb", 1), "LG22": ("lgb", 22)}
NAME = {"LG": "LightGBM"}
KL = {"LG1": "KL0", "LG22": "KL0"}  # КЛ базы: у LG1 K1p внутри ряда, снаружи КЛ0; у LG22 КЛ0
BASE = {"LG1": gbm.LCfg(1, SEEDS), "LG22": gbm.LCfg(22, SEEDS)}

CAND = {
    "LG1": {"I117": ("FEAT", "117 входов из 234 (½): верхние по gain модели якоря (по обучению якоря)", {"topk": 117}),
            "I58": ("FEAT", "58 входов (¼) по gain модели якоря", {"topk": 58}),
            "T250": ("TREES", "потолок 250 деревьев (ES внутри потолка) вместо 1568", {"trees": 250}),
            "T150": ("TREES", "потолок 150 деревьев (ES внутри потолка)", {"trees": 150}),
            "L8": ("LEAVES", "num_leaves не более 8 в каждом шаге (у базы 16, 6, 8, 72, 4)", {"leaves": 8}),
            "M2": ("MIN", "min_data_in_leaf ×2 в каждом шаге", {"mdl": 2})},
    "LG22": {"I117": ("FEAT", "117 входов из 234 (½): верхние по gain модели якоря (по обучению якоря)", {"topk": 117}),
             "I58": ("FEAT", "58 входов (¼) по gain модели якоря", {"topk": 58}),
             "T600": ("TREES", "600 деревьев без ES вместо n_json = 1471", {"trees": 600}),
             "T400": ("TREES", "400 деревьев без ES", {"trees": 400}),
             "L64": ("LEAVES", "num_leaves 64 вместо 182", {"leaves": 64}),
             "M2": ("MIN", "min_data_in_leaf ×2 (116 вместо 58)", {"mdl": 2})}}
DIMS = {"LG1": ("FEAT", "TREES", "LEAVES", "MIN"), "LG22": ("FEAT", "TREES", "LEAVES", "MIN")}
FAMILY: dict = {}
SIDE_NOTE = {"LG1": "", "LG22": ""}

CODE_FILES = ("spec.py", "gbm.py", "evalr.py", "lad.py", "run.py")
EXT = ("t3/eng.py", "t3/core.py", "t3/post.py", "t3/c2core.py", "t3/c2final.py", "t3/keys.py", "t3c3/fit.py", "t3c5/fit.py", "t2s4/sel.py", "t2s4/reg.py",
       "kal/calc.py", "kal/evalu.py", "common/data.py", "common/wf.py", "common/m17.py", "common/m17_table.py", "common/evalq.py", "stat/boot.py", "stat/core.py", "stat/series.py")


def hmap() -> dict:
    return {c: v[1] for c, v in CELLS.items()}


def rid(cell: str, k: str) -> str:
    return f"{PFX}.{cell}.{k}"


def cell_h(cell: str) -> int:
    return CELLS[cell][1]


def ladder(cell: str, dim: str) -> list:
    return [k for k, v in CAND[cell].items() if v[0] == dim]


def cfg_of(cell: str, k: str):
    from dataclasses import replace
    return replace(BASE[cell], **CAND[cell][k][2])


def series_path(cell: str, k: str, stage: str, seed: int) -> Path:
    """Ряд зерна: стадия в имени (`.dev.` / `.full.`), чтобы читатель окон их различал (класс № 223 а)."""
    return OUT / f"{PFX}.{cell}.{k}.{stage}.s{seed}.parquet"


def av_path(cell: str, k: str, stage: str) -> Path:
    return OUT / f"{PFX}.{cell}.{k}.av.{stage}.s0.parquet"


def code_sha() -> str:
    d = Path(__file__).parent
    h = hashlib.sha256("".join(f"{n}:{(d / n).read_bytes().hex()}" for n in CODE_FILES if (d / n).exists()).encode())
    for n in EXT:
        h.update(f"{n}:".encode() + (G / n).read_bytes())
    return h.hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()
