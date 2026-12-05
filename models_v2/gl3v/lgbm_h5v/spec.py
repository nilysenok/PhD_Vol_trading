"""Константы, блоки признаков, конфигурации и пути листа В16-RVI5. Определения — `docs/plany/lgbm/gipotezy_h5_r7/PORYADOK.md` и карточки H5-25, H5-26; после регистрации (REGISTR.md) не меняются.

Общее с листами В14-H5R5 / В15-H5X (граница dev, зёрна, якоря, годы, условия приёма, известные ответы) берётся импортом (`lgbm_h5b.spec`, `lgbm_h5c.spec`).
Внешние ряды — `data/regen/gl3v_lgbm/vneshnie/` (только чтение; sha — `SHA256SUMS.txt`); строки позже 2021-12-31 отбрасываются при чтении (предикат), строки ≥ 2026-03-02 не читаются никогда.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import spec as S5
from models_v2.gl3v.lgbm_h5c import spec as S5C

REPO = S5.REPO
DOC = REPO / "docs/plany/lgbm/gipotezy_h5_r7"
TABLES = DOC / "tablitsy"
OUT = REPO / "data/regen/gl3v_lgbm/h5v"
EXT = REPO / "data/regen/gl3v_lgbm/vneshnie"
SUMS = EXT / "SHA256SUMS.txt"
CUT = S5.CUT  # dev: дата и дата цели ≤ 2021-12-31
NEVER = pd.Timestamp("2026-03-02")  # строки с этой даты и позже не читаются никогда
SEEDS, ANCHORS, YEARS, H = S5.SEEDS, S5.ANCHORS, S5.YEARS, S5.H
LAG = 252  # контроль «сдвиг»: блок сдвинут циклически на 252 строки внутри бумаги
DEFECT, N_DEFECT, DEFECT_TICKER = S5C.DEFECT, S5C.N_DEFECT, S5C.DEFECT_TICKER
REF_DEV_BASE, REF_DEV, LNF_TOL, M17_TOL = S5.REF_DEV_BASE, S5.REF_DEV, S5.LNF_TOL, S5.M17_TOL
REF_DEV_BASE_X = 0.361482  # H5-7.SREZ над базой с исключением IRAO (В15-H5X, B0X)
REF_T19_BASE, REF_T19, PLANKA, GOAL = S5.REF_T19_BASE, S5.REF_T19, S5.PLANKA, 0.372
ANN = float(np.log(100.0) + 0.5 * np.log(252.0))  # ln(100·√252): дневная дисперсия → годовая волатильность в процентах (единицы RVI)
EPS_SDVIG = 0.01  # допуск плоского профиля Д1 (testy.md п. 4)
KS = (-2, -1, 0, 1)

# источник: (файл, столбец даты, столбцы значений); сдвиг в сессиях (0 — известно на закрытие d; 1 — последняя дата источника строго раньше d)
SERIES = {"RVI": ("iss_RVI_history.csv", "tradedate", ("close",), 0), "IMOEX": ("iss_IMOEX_history.csv", "tradedate", ("high", "low"), 0),
          "USD": ("cbr_usd_rub_official.csv", "date_of_rate", ("rub_per_usd",), 0), "VIX": ("fred_VIXCLS.csv", "date", ("value",), 1),
          "OVX": ("fred_OVXCLS.csv", "date", ("value",), 1), "BRENT": ("fred_DCOILBRENTEU.csv", "date", ("value",), 1)}
ASOF = ("USD",)  # источник со сдвигом 0, выравниваемый «последняя строка ≤ d» (курс ЦБ действует до следующей строки; в файле нет строк за понедельники)
# признак → источник (и сдвиг берётся у источника)
FEAT_SRC = {"lnrvi": "RVI", "prem5": "RVI", "prem22": "RVI", "drvi5": "RVI", "drvi22": "RVI",
            "imx_r1": "IMOEX", "imx_r5": "IMOEX", "imx_r22": "IMOEX", "usd5": "USD", "vix1": "VIX", "ovx1": "OVX", "brent5": "BRENT"}
FEATS_ALL = ("lnrvi", "prem5", "prem22", "drvi5", "drvi22", "imx_r1", "imx_r5", "imx_r22", "usd5", "vix1", "ovx1", "brent5")  # все признаки задания: проверка сдвига Д1 — по всем
D1_BLOCKED = ("prem5",)  # не прошёл корреляционную Д1 (SDVIG.csv, SDVIG_RAZBOR.csv: пик на k = +1 сверх допуска) — в блоки не входит
BLOCK_A = ("lnrvi", "prem22", "drvi5", "drvi22")
BLOCK_B = BLOCK_A + ("imx_r1", "imx_r5", "imx_r22", "usd5", "vix1", "ovx1", "brent5")
BLOCKS = {"A": BLOCK_A, "B": BLOCK_B}


@dataclass(frozen=True)
class Config:
    """id; блок входов (None — GF175 без добавок | A | B); контроль (None | S — сдвиг 252); исключение задетых пар IRAO (мир с исключением)."""
    id: str
    block: str | None = None
    control: str | None = None
    excl: bool = False


CONFIGS = {c.id: c for c in (
    Config("B0"), Config("B0X", excl=True),
    Config("H5-25", "A"), Config("H5-25.S", "A", "S"), Config("H5-25X", "A", excl=True),
    Config("H5-26", "B"), Config("H5-26.S", "B", "S"), Config("H5-26X", "B", excl=True))}
STAGES = ("H5-25", "H5-26")
CONTROL = {"H5-25": "H5-25.S", "H5-26": "H5-26.S"}
XWORLD = {"H5-25": "H5-25X", "H5-26": "H5-26X"}
N_MODELS = len(CONFIGS) * len(SEEDS) * len(ANCHORS)  # 72
LABEL = {"B0": "GF175 (воспроизведение)", "B0X": "GF175 с исключением IRAO"}


def mk_paths(root) -> S5.Paths:
    """Пути `lgbm_h5b.spec.Paths` с выходом этого листа."""
    return S5.Paths(root=Path(root), out=OUT, tables=TABLES, doc=DOC)
