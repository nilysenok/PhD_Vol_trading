"""Константы, конфигурации и пути листа В23-H5LN. Определения — `docs/plany/lgbm/gipotezy_h5_r14/` (H5-72, PORYADOK); после регистрации (REGISTR.md) не меняются.

Общее с листами В14-H5R5 / В20-H5L / В22-H5LIN (граница dev, зёрна, якоря, годы, условия приёма, известные ответы) — импортом (`lgbm_h5b.spec`, `lgbm_h5n.spec`).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h5b import spec as S5
from models_v2.gl3v.lgbm_h5n import spec as SN

REPO = S5.REPO
DOC = REPO / "docs/plany/lgbm/gipotezy_h5_r14"
TABLES = DOC / "tablitsy"
OUT = REPO / "data/regen/gl3v_lgbm/h5q"
NEVER = pd.Timestamp("2026-03-02")  # строки и бары с этой даты и позже не читаются никогда
CUT, SEEDS, ANCHORS, YEARS, H = S5.CUT, S5.SEEDS, S5.ANCHORS, S5.YEARS, S5.H
REF_DEV_BASE, REF_DEV, LNF_TOL, M17_TOL = S5.REF_DEV_BASE, S5.REF_DEV, S5.LNF_TOL, S5.M17_TOL
REF_T19_BASE, REF_T19, PLANKA, GOAL = S5.REF_T19_BASE, S5.REF_T19, S5.PLANKA, 0.372
FULL_BASE_H57 = 0.620229  # правило ворот full: не хуже H5-7.SREZ (М17 full)
LN_EPS = 1e-6  # z = ln(max(x, 0) + LN_EPS) для всех 15 входов (карточка H5-72)
LIN_LAMBDA = 40.0  # linear_lambda: 43 (min_child_samples) × 0,946 (медианная дисперсия ln-входов, якорь 2017) = 40,7 → 40; одно значение, объявлено до счёта
EXTRA_LIN = (("linear_tree", True), ("linear_lambda", LIN_LAMBDA))
N_DEFICIT_MAX = SN.N_DEFICIT_MAX  # пар без строки соседа на дату d (все 2014–2015); больше — отказ


@dataclass(frozen=True)
class Config:
    """id; новые параметры LightGBM (пусто — GF175); ln — входы в шкале ln; control — None | N (признаки соседней бумаги на ту же дату d)."""
    id: str
    extra: tuple = ()
    ln: bool = True
    control: str | None = None


CONFIGS = {c.id: c for c in (
    Config("B0W", ln=False),  # только проверка пути (--known): сырые входы, параметры выключены = GF175 побитно, не хранится
    Config("B0.L"),  # вторая база: GF175 на ln-входах
    Config("H5-72", EXTRA_LIN), Config("H5-72.N", EXTRA_LIN, control="N"))}
STAGES = ("H5-72",)
CONTROLS = {"H5-72": "H5-72.N"}
BASE_LN = "B0.L"
REFERENCE = "B0.N"  # готовый ряд В22-H5LIN (`lgbm_h5n`): GF175 на сырых чужих признаках
STORED = ("B0.L", "H5-72", "H5-72.N")
ROWS = SN.ROWS  # (метка, ансамбль с GF175); обе строки — КЛ1 → срез
N_MODELS = 9 * len(STORED)  # 27
BASES = ("B0",)  # готовый ряд `lgbm_h5c` (импорт, не обучается)
LABEL = {"B0": "GF175 (воспроизведение)"}


def mk_paths(root) -> S5.Paths:
    """Пути `lgbm_h5b.spec.Paths` с выходом этого листа."""
    return S5.Paths(root=Path(root), out=OUT, tables=TABLES, doc=DOC)
