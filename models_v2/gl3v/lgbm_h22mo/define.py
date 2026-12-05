"""Определение H22-70 и чистые правила (записаны в PORYADOK.md до счёта): вес F3, отказ на дате вне dev, «плохой» режим года, место полного набора среди 17, правило приёма. После просмотра не меняются."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22bag import define as DF
from models_v2.gl3v.lgbm_h22c.env import gmix

CUT_DEV = DF.CUT_DEV
SEEDS, YEARS, B_ALL = DF.SEEDS, DF.YEARS, tuple(range(1, DF.B + 1))
BAD_RATIO = 1.10  # «плохо»: М17 года больше 1,10 × медианы (описательный порог, не критерий приёма)
HALF_TOL = 1.0  # |разность половин| ≤ 1 % М17
NOTE = "выбор члена сделан после просмотра dev"


def check_cut(D: pd.DataFrame, cut: pd.Timestamp = CUT_DEV) -> None:
    """Отказ: пустой кадр, дата прогноза или дата цели t⁺ позже cut (только dev)."""
    if len(D) == 0:
        raise ValueError("пустой кадр строк")
    if pd.to_datetime(D["date"]).max() > cut or pd.to_datetime(D["tp"]).max() > cut:
        raise ValueError(f"отказ: строка с датой прогноза или t⁺ позже {cut.date()} (только dev)")


def pre_mix(f3, mon, w_f3: float) -> np.ndarray:
    """Ряд до слоёв: ln F = w_F3 · ln F3 + (1 − w_F3) · ln MON. w_F3 = 0 — ряд MON побитно, F3 не читается (может быть None / NaN); w_F3 = 1 — F3; ½ — ансамбль ENS / BAG (`gmix`, как у ens3)."""
    if not 0.0 <= w_f3 <= 1.0:
        raise ValueError(f"вес F3 {w_f3} вне [0, 1]")
    if w_f3 == 0.0:
        return np.array(mon, float)
    if w_f3 == 1.0:
        return np.array(f3, float)
    return gmix(np.asarray(f3, float), np.asarray(mon, float), 1.0 - w_f3)


def bad_year(m17_year: float, ref_median: float, ratio: float = BAD_RATIO) -> bool:
    """«Плохой» режим года: М17 года > ratio × медианы М17 года у справочного семейства (не ENS.K и не полный набор: порог не круговой)."""
    return bool(m17_year > ratio * ref_median)


def rank_z(full: float, singles) -> tuple:
    """(ранг, z) полного набора среди len(singles) + 1 реализаций: ранг 1 — лучший (меньше QLIKE), z = (полный − среднее) / sd (ddof = 1)."""
    s = np.asarray(singles, float)
    return int(1 + (s < full).sum()), float((full - s.mean()) / s.std(ddof=1))


def all_better_than(m17s, median: float) -> int:
    """Сколько реализаций строго лучше (ниже) медианы."""
    return int((np.asarray(m17s, float) < median).sum())


def half_diff(h1: float, h2: float, whole: float) -> float:
    """Разность половин, % М17 версии: (М17(b 1–8) − М17(b 9–16)) / М17 · 100."""
    return 100.0 * (h1 - h2) / whole


def accept(cond_r2: dict, no2020: float, half_pct: float, n_better_median: int, n_singles: int, ctrl_gain: float, gain: float) -> dict:
    """Правило приёма В20-MON (Л-025): R2 (а)–(д) к BAG (все True, без None), плюс без 2020 года (> 0), |половины| ≤ 1 %, все одиночные лучше медианы одиночных BAG; контроль < ½ эффекта (R2)."""
    r2 = all(v is True for v in cond_r2.values())
    out = {"R2_а-д": r2, "плюс_без_2020": bool(no2020 > 0), "половины_≤1%": bool(abs(half_pct) <= HALF_TOL),
           "все_одиночные_лучше_медианы_BAG": bool(n_better_median == n_singles), "контроль_<_½_эффекта": bool(ctrl_gain < 0.5 * gain)}
    out["принято"] = all(out.values())
    return out
