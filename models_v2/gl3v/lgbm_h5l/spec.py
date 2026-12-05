"""Константы, конфигурации и пути листа В20-H5L. Определения — `docs/plany/lgbm/gipotezy_h5_r11/` (H5-62, H5-63, H5-64, PORYADOK); после регистрации (REGISTR.md) не меняются.

Общее с листами В14-H5R5 / В15-H5X (граница dev, зёрна, якоря, годы, условия приёма, известные ответы) — импортом (`lgbm_h5b.spec`, `lgbm_h5c.spec`).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h5b import spec as S5
from models_v2.gl3v.lgbm_h5c import spec as S5C

REPO = S5.REPO
DOC = REPO / "docs/plany/lgbm/gipotezy_h5_r11"
TABLES = DOC / "tablitsy"
OUT = REPO / "data/regen/gl3v_lgbm/h5l"
NEVER = pd.Timestamp("2026-03-02")  # строки и бары с этой даты и позже не читаются никогда
CUT, SEEDS, ANCHORS, YEARS, H = S5.CUT, S5.SEEDS, S5.ANCHORS, S5.YEARS, S5.H
REF_DEV_BASE, REF_DEV, LNF_TOL, M17_TOL = S5.REF_DEV_BASE, S5.REF_DEV, S5.LNF_TOL, S5.M17_TOL
REF_T19_BASE, REF_T19, PLANKA, GOAL = S5.REF_T19_BASE, S5.REF_T19, S5.PLANKA, 0.372
FULL_BASE_H57 = 0.620229  # правило ворот full: не хуже H5-7.SREZ (М17 full)
MAX_DELTA_STEP = 2.0  # H5-63: как QO h22, записано в карточке до счёта
WINDOWS = ((3, 7), (8, 12))  # H5-62 (цель) и H5-62.C (контроль): дни вперёд от t


@dataclass(frozen=True)
class Config:
    """id; вид (chain — модель якоря цепочки GF175, tr — модель каждого года Y); потеря (ln — L2 на ln-цели, gamma — gamma на RV, l2 — L2 на RV / s);
    окно цели (lo, hi) дней вперёд (None — RV(t+5)); исключение пар IRAO; skip — сдвиг границы обучения TR назад (0 — Y−1, 1 — Y−2)."""
    id: str
    kind: str = "chain"
    loss: str = "ln"
    win: tuple | None = None
    excl: bool = False
    skip: int = 0


CONFIGS = {c.id: c for c in (
    Config("B0W"), Config("B0XW", excl=True),  # только проверка обёртки (--known), не хранятся
    Config("H5-62", win=WINDOWS[0]), Config("H5-62.C", win=WINDOWS[1]),
    Config("H5-63", loss="gamma", excl=True), Config("H5-63.L", loss="l2", excl=True),
    Config("H5-64", "tr"), Config("H5-64.C", "tr", skip=1))}
STAGES = ("H5-62", "H5-63", "H5-64")
CONTROLS = {"H5-62": "H5-62.C", "H5-63": "H5-63.L", "H5-64": "H5-64.C"}
STORED = tuple(c for cs in ((s, CONTROLS[s]) for s in STAGES) for c in cs)
# строки приёма: (метка, ансамбль с GF175, КЛ1); у H5-63 добавлены строки «без КЛ1»
ROW_SAMA, ROW_HALF = "сама", "½ с GF175"
ROWS = {s: ((ROW_SAMA, False, True), (ROW_HALF, True, True)) for s in STAGES}
ROWS["H5-63"] += ((ROW_SAMA + ", без КЛ1", False, False), (ROW_HALF + ", без КЛ1", True, False))
N_MODELS = 9 * 4 + 15 * 2  # 66
BASES = ("B0", "B0X")  # готовые ряды `lgbm_h5c` (импорт, не обучаются)
LABEL = {"B0": "GF175 (воспроизведение)", "B0X": "GF175 с исключением IRAO"}


def anchors_of(cfg: Config) -> tuple:
    """Якоря шагов: цепочка — 2017 / 2019 / 2021 (каждый прогнозирует свои годы), TR — каждый год 2017…2021."""
    return YEARS if cfg.kind == "tr" else ANCHORS


def mk_paths(root) -> S5.Paths:
    """Пути `lgbm_h5b.spec.Paths` с выходом этого листа."""
    return S5.Paths(root=Path(root), out=OUT, tables=TABLES, doc=DOC)
