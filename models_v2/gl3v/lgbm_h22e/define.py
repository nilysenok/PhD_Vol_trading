"""Определения В22-CHLEN (записаны в PORYADOK.md до счёта; после просмотра не меняются): равновесное среднее трёх в ln, копия MON, сдвиг контроля на 252 сессии, отказ вне dev, правило прохода 1 и прохода 2."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22bag import define as DF

CUT_DEV = DF.CUT_DEV
SEEDS, YEARS, B_ALL = DF.SEEDS, DF.YEARS, tuple(range(1, DF.B + 1))
B8 = tuple(range(1, 9))
SHIFT = 252  # контроль: ряд кандидата, сдвинутый циклически на 252 сессии внутри бумаги
FORBIDDEN = ("full", "gate", "vorota", "_add_", "fwd", "OTL")
NOTE = "dev-ряд кандидата просмотрен раньше к другому эталону (ENS.K)"
SPREAD_BAG16 = 0.0315  # разброс (max − min) одиночных BAG на b = 1…16 (В17-BAG), условие (е) прохода 2


def check_cut(D: pd.DataFrame, cut: pd.Timestamp = CUT_DEV) -> None:
    """Отказ: пустой кадр, дата прогноза или дата цели t⁺ позже cut (только dev)."""
    if len(D) == 0:
        raise ValueError("пустой кадр строк")
    if pd.to_datetime(D["date"]).max() > cut or pd.to_datetime(D["tp"]).max() > cut:
        raise ValueError(f"отказ: строка с датой прогноза или t⁺ позже {cut.date()} (только dev)")


def mean3(f3, mon, x) -> np.ndarray:
    """Равновесное среднее трёх в ln: F = exp((ln F3 + ln MON + ln X) / 3) — «BAG3» до слоёв; ⅓ каждому, веса не подбираются."""
    return np.exp((np.log(np.asarray(f3, float)) + np.log(np.asarray(mon, float)) + np.log(np.asarray(x, float))) / 3.0)


def copy_mon(f3, mon) -> np.ndarray:
    """Строка сравнения «третий член = копия усреднённого MON»: вес MON ⅔, F3 ⅓ (простое увеличение веса MON)."""
    return mean3(f3, mon, mon)


def shift_cyclic(x, tickers, dates, k: int = SHIFT) -> np.ndarray:
    """Контроль: внутри каждой бумаги (строки по возрастанию даты) значение строки i заменяется значением строки i − k по кругу. Распределение и автокорреляция ряда сохраняются, привязка ко времени разрушается."""
    x, t, d = np.asarray(x, float), np.asarray(tickers), np.asarray(dates)
    out = np.empty_like(x)
    order = np.lexsort((d, t))
    ts = t[order]
    cuts = np.flatnonzero(ts[1:] != ts[:-1]) + 1
    for g in np.split(order, cuts):
        if len(g) <= k:
            raise ValueError(f"сдвиг на {k} сессий: у бумаги {t[g[0]]} только {len(g)} строк")
        out[g] = np.roll(x[g], k)
    return out


def accept1(r2: dict, no2020: float, ctrl_gain: float, gain: float, copy_gain: float) -> dict:
    """Проход 1 (Л-028): R2 (а)–(д) к BAG (все True) + плюс без 2020 года + контроль < ½ эффекта + эффект больше, чем у строки «копия MON». Судится строка «BAG3 с кандидатом»."""
    out = {"R2_а-д": all(v is True for v in r2.values()), "плюс_без_2020": bool(no2020 > 0), "контроль_<_½_эффекта": bool(gain > 0 and ctrl_gain < 0.5 * gain), "больше_копии_MON": bool(gain > copy_gain)}
    out["прошёл"] = all(out.values())
    return out


def accept2(r2: dict, spread_cand: float, spread_bag8: float, no2020: float) -> dict:
    """Проход 2: (а)–(д) R2 к BAG8; (е) разброс 8 одиночных реализаций меньше разброса одиночных BAG на тех же b = 1…8 И меньше 0,0315 (обе читки); (ж) плюс без 2020 года."""
    out = {"R2_а-д": all(v is True for v in r2.values()), "е_меньше_BAG8": bool(spread_cand < spread_bag8), "е_меньше_0.0315": bool(spread_cand < SPREAD_BAG16), "ж_плюс_без_2020": bool(no2020 > 0)}
    out["принято"] = all(out.values())
    return out


def spread(m17s) -> float:
    """Разброс одиночных реализаций: max − min М17 dev."""
    a = np.asarray(m17s, float)
    return float(a.max() - a.min())
