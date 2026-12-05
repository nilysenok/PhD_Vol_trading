"""Константы, конфигурации и пути листа В21-H5P. Определения — `docs/plany/lgbm/gipotezy_h5_r12/` (H5-61, H5-65, PORYADOK); после регистрации (REGISTR.md) не меняются.

Общее с листами В14-H5R5 / В15-H5X / В20-H5L (граница dev, зёрна, якоря, годы, условия приёма, известные ответы) — импортом (`lgbm_h5b.spec`, `lgbm_h5l.spec`).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from models_v2.gl3v.lgbm_h5b import spec as S5
from models_v2.gl3v.lgbm_h5l import spec as S5L

REPO = S5.REPO
DOC = REPO / "docs/plany/lgbm/gipotezy_h5_r12"
TABLES = DOC / "tablitsy"
OUT = REPO / "data/regen/gl3v_lgbm/h5p"
NEVER = S5L.NEVER  # строки и бары с этой даты и позже не читаются никогда
CUT, SEEDS, ANCHORS, YEARS, H = S5.CUT, S5.SEEDS, S5.ANCHORS, S5.YEARS, S5.H
REF_DEV_BASE, REF_DEV, LNF_TOL, M17_TOL = S5.REF_DEV_BASE, S5.REF_DEV, S5.LNF_TOL, S5.M17_TOL
REF_T19_BASE, REF_T19, PLANKA, GOAL = S5.REF_T19_BASE, S5.REF_T19, S5.PLANKA, 0.372
REF_H1_DEV = 0.267819  # М17 dev H1-5.OBA (ансамбль зёрен), известный ответ листа
REF_H61_PIT = 0.224  # диагностика В19-SV5 (PIT-вес), эффект к H5-7.SREZ, %; допуск 0,02 п. п.
H61_TOL = 0.02
PREDICT_K = 5  # прогноз h5 — строка с горизонтом 5


@dataclass(frozen=True)
class Config:
    """id; горизонты обучения (дни вперёд от t); kcol — есть ли 16-й столбец k; прогноз — строка с k = PREDICT_K."""
    id: str
    horizons: tuple
    kcol: bool = True


CONFIGS = {c.id: c for c in (
    Config("B0P", (5,), False),  # только проверка обёртки (--known), не хранится
    Config("H5-65", (3, 4, 5, 6, 7)),
    Config("H5-65.C", (8, 9, 10, 11, 12)))}
STORED = ("H5-65", "H5-65.C")
STAGES = ("H5-65", "H5-61")
CONTROLS = {"H5-65": "H5-65.C", "H5-61": "H5-61.C"}
ROW_SAMA, ROW_HALF, ROW_MIX = "сама", "½ с GF175", "смесь PIT"
ROWS = {"H5-65": ((ROW_SAMA, False), (ROW_HALF, True)), "H5-61": ((ROW_MIX, False),)}  # (метка, ансамбль с GF175 — только у H5-65)
N_MODELS = 18
BASES = ("B0",)  # готовый ряд `lgbm_h5c` (импорт, не обучается)
LABEL = {"B0": "GF175 (воспроизведение)"}


def mk_paths(root) -> S5.Paths:
    """Пути `lgbm_h5b.spec.Paths` с выходом этого листа."""
    return S5.Paths(root=Path(root), out=OUT, tables=TABLES, doc=DOC)
