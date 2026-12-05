"""Константы, конфигурации и пути листа В22-H5LIN. Определения — `docs/plany/lgbm/gipotezy_h5_r13/` (H5-70, H5-71, PORYADOK); после регистрации (REGISTR.md) не меняются.

Общее с листами В14-H5R5 / В15-H5X / В20-H5L (граница dev, зёрна, якоря, годы, условия приёма, известные ответы) — импортом (`lgbm_h5b.spec`, `lgbm_h5c.spec`).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h5b import spec as S5

REPO = S5.REPO
DOC = REPO / "docs/plany/lgbm/gipotezy_h5_r13"
TABLES = DOC / "tablitsy"
OUT = REPO / "data/regen/gl3v_lgbm/h5n"
NEVER = pd.Timestamp("2026-03-02")  # строки и бары с этой даты и позже не читаются никогда
CUT, SEEDS, ANCHORS, YEARS, H = S5.CUT, S5.SEEDS, S5.ANCHORS, S5.YEARS, S5.H
REF_DEV_BASE, REF_DEV, LNF_TOL, M17_TOL = S5.REF_DEV_BASE, S5.REF_DEV, S5.LNF_TOL, S5.M17_TOL
REF_T19_BASE, REF_T19, PLANKA, GOAL = S5.REF_T19_BASE, S5.REF_T19, S5.PLANKA, 0.372
FULL_BASE_H57 = 0.620229  # правило ворот full: не хуже H5-7.SREZ (М17 full)
LIN_LAMBDA, BYNODE = 100.0, 0.5  # H5-70 / H5-71: одно значение, объявлено в карточках до счёта
EXTRA_LIN = (("linear_tree", True), ("linear_lambda", LIN_LAMBDA))
EXTRA_RND = (("extra_trees", True), ("feature_fraction_bynode", BYNODE))
N_DEFICIT_MAX = 27  # пар без строки соседа на дату d (все 2014–2015); больше — отказ


@dataclass(frozen=True)
class Config:
    """id; новые параметры LightGBM (пары имя-значение, пусто — GF175); контроль (None | N — признаки соседней по алфавиту бумаги на ту же дату d)."""
    id: str
    extra: tuple = ()
    control: str | None = None


CONFIGS = {c.id: c for c in (
    Config("B0W"),  # только проверка пути (--known): выключенные параметры = GF175 побитно, не хранится
    Config("H5-70", EXTRA_LIN), Config("H5-70.N", EXTRA_LIN, "N"),
    Config("H5-71", EXTRA_RND), Config("H5-71.N", EXTRA_RND, "N"),
    Config("B0.N", (), "N"))}  # справочная: GF175 на чужих признаках
STAGES = ("H5-70", "H5-71")
CONTROLS = {s: f"{s}.N" for s in STAGES}
REFERENCE = "B0.N"
STORED = ("H5-70", "H5-70.N", "H5-71", "H5-71.N", "B0.N")
ROWS = (("сама", False), ("½ с GF175", True))  # (метка, ансамбль с GF175); обе строки — КЛ1 → срез
N_MODELS = 9 * len(STORED)  # 45
BASES = ("B0",)  # готовый ряд `lgbm_h5c` (импорт, не обучается)
LABEL = {"B0": "GF175 (воспроизведение)"}


def mk_paths(root) -> S5.Paths:
    """Пути `lgbm_h5b.spec.Paths` с выходом этого листа."""
    return S5.Paths(root=Path(root), out=OUT, tables=TABLES, doc=DOC)
