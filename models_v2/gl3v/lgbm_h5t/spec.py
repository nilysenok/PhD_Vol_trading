"""Константы, конфигурации и пути листа В18-H5TURN. Определения — `docs/plany/lgbm/gipotezy_h5_r9/PORYADOK.md`, карточки H5-50, H5-52; после регистрации (REGISTR.md) не меняются.

Общее с листами В14-H5R5 / В15-H5X (граница dev, зёрна, якоря, годы, условия приёма, известные ответы) — импортом (`lgbm_h5b.spec`, `lgbm_h5c.spec`).
Признаки — таблица `ZT.parquet` (столбцы z̃ и контроли кода `r8feat`), строки date ≤ 2021-12-31.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h5b import spec as S5

REPO = S5.REPO
DOC = REPO / "docs/plany/lgbm/gipotezy_h5_r9"
TABLES = DOC / "tablitsy"
OUT = REPO / "data/regen/gl3v_lgbm/h5t"
ZT = OUT / "ZT.parquet"  # таблица признаков (date, ticker, z_*, zt_*, zn_*, zs_*) для turn5, onsh22
DIAG8 = REPO / "docs/plany/lgbm/gipotezy_h5_r8/diag"  # r8feat.py — определения признаков (импорт без правки)
SLOI8 = DIAG8 / "SLOI.csv"  # справка: слой H5-41 (В17-H5T)
NEVER = pd.Timestamp("2026-03-02")  # строки и бары с этой даты и позже не читаются никогда
CUT, SEEDS, ANCHORS, YEARS, H = S5.CUT, S5.SEEDS, S5.ANCHORS, S5.YEARS, S5.H
REF_DEV_BASE, REF_DEV, LNF_TOL, M17_TOL = S5.REF_DEV_BASE, S5.REF_DEV, S5.LNF_TOL, S5.M17_TOL
REF_T19_BASE, REF_T19, PLANKA, GOAL = S5.REF_T19_BASE, S5.REF_T19, S5.PLANKA, 0.372
FULL_BASE_H57 = 0.620229  # правило ворот full: не хуже H5-7.SREZ (М17 full)
NAMES = ("turn5", "onsh22")
INPUTS = {"H5-50": ("turn5",), "H5-52": ("turn5", "onsh22")}
PREFIX = {None: "zt_", "N": "zn_", "S": "zs_"}  # z̃ ступени | z̃ соседней бумаги | z̃ своей бумаги на 252 сессии раньше
STAGES = ("H5-50", "H5-52")


@dataclass(frozen=True)
class Config:
    """id; ступень (None — GF175 без добавок | H5-50 | H5-52); контроль (None | N — чужая бумага | S — сдвиг 252)."""
    id: str
    stage: str | None = None
    control: str | None = None


CONFIGS = {c.id: c for c in (
    Config("B0"),
    Config("H5-50", "H5-50"), Config("H5-50.N", "H5-50", "N"), Config("H5-50.S", "H5-50", "S"),
    Config("H5-52", "H5-52"), Config("H5-52.N", "H5-52", "N"), Config("H5-52.S", "H5-52", "S"))}
CONTROLS = {s: (f"{s}.N", f"{s}.S") for s in STAGES}
N_MODELS = len(CONFIGS) * len(SEEDS) * len(ANCHORS)  # 63
LABEL = {"B0": "GF175 (воспроизведение)"}


def input_cols(cfg: Config) -> list:
    """Столбцы таблицы признаков, подключаемые к 15 входам GF175 (пусто у B0)."""
    return [PREFIX[cfg.control] + n for n in INPUTS[cfg.stage]] if cfg.stage else []


def mk_paths(root) -> S5.Paths:
    """Пути `lgbm_h5b.spec.Paths` с выходом этого листа."""
    return S5.Paths(root=Path(root), out=OUT, tables=TABLES, doc=DOC)
