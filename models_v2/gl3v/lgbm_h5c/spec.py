"""Константы, конфигурации и пути листа В15-H5X. Определения — `docs/plany/lgbm/gipotezy_h5_r6/PORYADOK.md`; после регистрации (REGISTR.md) не меняются.

Общее с листом В14-H5R5 (`lgbm_h5b.spec`: граница dev, зёрна, якоря, годы, условия приёма, известные ответы) берётся импортом.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from models_v2.gl3v.lgbm_h5b import spec as S5

REPO = S5.REPO
DOC = REPO / "docs/plany/lgbm/gipotezy_h5_r6"
TABLES = DOC / "tablitsy"
OUT = REPO / "data/regen/gl3v_lgbm/h5c"
FEATS = REPO / "data/regen/gl3v_lgbm/h1a/FEATURES.parquet"  # vol20, vol60, lx, lx5 (h1; только dev)
DEFECT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj/docs/plany/harj/DEFEKT/PARY.csv")  # только чтение
CUT, SEEDS, ANCHORS, YEARS, H = S5.CUT, S5.SEEDS, S5.ANCHORS, S5.YEARS, S5.H
VOL, BOTH = ("vol20", "vol60"), ("vol20", "vol60", "lx", "lx5")
LAG = 252  # контроль «сдвиг»: циклически на 252 строки внутри бумаги
N_DEFECT, DEFECT_TICKER = 23, "IRAO"  # пар h5 в PARY.csv
TICK_LEAVES, TICK_MIN_MCS = 4, 5  # правило H5-22: листьев 4, min_child_samples = max(5, round(m0·n_бумаги/n_всех))
HAR_MIN_ROWS = 100  # строк МНК на бумагу; меньше — отказ

# известные ответы (допуски объявлены в PORYADOK.md до счёта)
REF_DEV_BASE, REF_DEV, LNF_TOL, M17_TOL = S5.REF_DEV_BASE, S5.REF_DEV, S5.LNF_TOL, S5.M17_TOL
REF_T19_BASE, REF_T19, PLANKA, GOAL = S5.REF_T19_BASE, S5.REF_T19, S5.PLANKA, 0.372


@dataclass(frozen=True)
class Config:
    """id; вид (pool — общая модель, tick — по бумагам, har — только МНК); добавленные входы h1; контроль (None | S — сдвиг 252 | F — чужая бумага); HAR-опора; исключение пар IRAO."""
    id: str
    kind: str
    extra: tuple = ()
    control: str | None = None
    init: bool = False
    excl: bool = True


CONFIGS = {c.id: c for c in (
    Config("B0", "pool", excl=False), Config("B0X", "pool"),
    Config("H5-20", "pool", VOL), Config("H5-20.S", "pool", VOL, "S"),
    Config("H5-21", "pool", BOTH), Config("H5-21.S", "pool", BOTH, "S"),
    Config("H5-22", "tick"),  # ряд контроля «чужая бумага» (H5-22.F) — второй столбец f_foreign тех же моделей
    Config("H5-23", "pool", init=True), Config("H5-23.F", "pool", control="F", init=True),
    Config("HAR", "har", init=True))}
STAGES = ("H5-20", "H5-21", "H5-22", "H5-23")
CONTROL = {"H5-20": "H5-20.S", "H5-21": "H5-21.S", "H5-22": "H5-22.F", "H5-23": "H5-23.F"}
STORED = tuple(CONFIGS)  # конфигурации, у которых есть файлы обучения
N_MODELS = 9 * 8 + 9 * 17  # B0, B0X, H5-20, .S, H5-21, .S, H5-23, .F — по 9; H5-22 — 153
LABEL = {"B0": "GF175 (воспроизведение)", "B0X": "GF175 с исключением IRAO", "HAR": "HAR-опора (МНК)"}


def mk_paths(root) -> S5.Paths:
    """Пути `lgbm_h5b.spec.Paths` с выходом этого листа."""
    return S5.Paths(root=Path(root), out=OUT, tables=TABLES, doc=DOC)


def control_id(stage: str) -> str:
    return CONTROL[stage]
