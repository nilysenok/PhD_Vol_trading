"""Константы XGBoost по тикерам (карточка `docs/plany/xgb/tik/KARTOCHKA_STUPENEJ.md`, записана до счёта).

Диапазоны — таблица 2.6 диссертации (XGBoost); всё, что не в таблице, фиксировано (п. 0.5 карточки).
Правка любой константы меняет код ячейки и тем самым ключ кэша (store.code_sha).
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DIR = ROOT / "data/regen/gl3v/XGBTIK"
DOC = ROOT / "docs/plany/xgb/tik"
MATRIX = DIR / "matrica_234.parquet"
SETKA = DOC / "SETKA.csv"
VHODY = DOC / "VHODY_SHA.csv"
CELLS = DIR / "cells"

LAST_DATE = pd.Timestamp("2025-12-31")  # по дате прогноза строки позже не материализуются
ANCHORS = tuple(range(2017, 2026))
HORIZONS = (1, 5, 22)
EPS = 1e-10  # ln(RV + EPS) и обрезка прогноза снизу — как в проекте (t2/ctx.py)

# таблица 2.6, столбец XGBoost: (нижняя, верхняя граница)
RANGES = {"max_depth": (3, 8), "n_estimators": (500, 2000), "learning_rate": (0.01, 0.1),
          "subsample": (0.7, 0.9), "colsample_bytree": (0.5, 0.8), "min_child_weight": (5, 50),
          "reg_alpha": (0.0, 1.0), "reg_lambda": (0.0, 5.0)}
GRID_PARAMS = ("max_depth", "learning_rate", "subsample", "colsample_bytree", "min_child_weight", "reg_alpha", "reg_lambda")
NS = (500, 750, 1000, 1500, 2000)  # точки кривой валидации по числу деревьев
K_POINTS = 8
GRID_SEED = 2811
FIXED = {"objective": "reg:squarederror", "gamma": 0.0, "max_bin": 256, "tree_method": "hist", "seed": 42}

OWN_NAMES = ("rv", "rsv_pos", "rsv_neg", "rv_morning", "rv_midday", "rv_evening", "volume", "close", "bv", "jump",
             "rskew", "rkurt", "rv_annualized", "bv_annualized", "jump_annualized", "rv_d", "rv_w", "rv_2w", "rv_m",
             "rv_q", "jump_lag1", "jump_lag5", "jump_lag22")
IDX_RE = re.compile(r"^(rv|close|idx)_(MOEXMM|IMOEX|MOEXTL|MOEXEU|CNYRUB_TOM|RVI|MOEXCH|MOEXFN|MOEXCN|RGBI|MOEXOG)(_|$)")

# ступень -> (набор признаков, общая модель по всем бумагам, окно обучения в годах)
STAGES = {"T0": ("ALL", True, None), "T1": ("ALL", False, None), "T3a": ("OWN", False, None),
          "T3b": ("X122", False, None), "T4-2": ("ALL", False, 2), "T4-3": ("ALL", False, 3), "T4-4": ("ALL", False, 4)}


def stage_cols(stage: str, all_cols: list) -> list:
    """Имена признаков ступени из списка 234 (порядок файла): ALL — 234; OWN — 23; X122 — 23 собственных + 99 рыночных."""
    kind = STAGES[stage][0]
    own = [c for c in all_cols if c in OWN_NAMES]
    if kind == "ALL":
        return list(all_cols)
    if kind == "OWN":
        return own
    return own + [c for c in all_cols if IDX_RE.match(c) and c not in OWN_NAMES]


def stage_spec(stage: str, all_cols: list) -> dict:
    """Параметры ступени для ключа кэша."""
    kind, pool, window = STAGES[stage]
    return {"stage": stage, "kind": kind, "pool": pool, "window": window, "cols": stage_cols(stage, all_cols)}
