"""HARJ-CENTR: числа клетки, чтения и планки (блок 8). Определение М17 — одно, функции проекта (`harj_pod.pd_metr` → `harj_h1.metr`, `common.m17`, `common.evalq`). Шесть чисел: М17 full и тест 2019 при h = 1, 5, 22.
Чтение А (каноническое): среднее по 17 бумагам QLIKE бумаги, год даты прогноза 2017–2025, `rv > 0`. Чтение Б (справочное, чат XGBoost): то же без строк с датой цели `tp` позже 31.12.2025; тест 2019 в обоих одинаков.
Отклонение = факт / цель − 1, % (`pd_metr.pct`); D — наибольшее по модулю из шести; D_Б — то же с тремя full в чтении Б. Планки: 0 — D ≤ 2 % и D_Б ≤ 2 %; 1 — D ≤ 1,5 %; 2 — D ≤ 1 % (1 и 2 требуют 0); граница включается."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.harj_pod import pd_metr as PM

from . import ct_spec as S

LAST_B = pd.Timestamp("2025-12-31")  # чтение Б: дата цели не позже
EPS_BAND = PM.EPS_BAND
BANDS = {0: 2.0, 1: 1.5, 2: 1.0}  # планка → наибольшее допустимое D, %


def m17_full(fr: pd.DataFrame) -> float:
    """М17 full, чтение А."""
    return PM.m17_window(fr, "full")


def reading_b(fr: pd.DataFrame) -> pd.DataFrame:
    """Кадр чтения Б: без строк с датой цели позже 31.12.2025 (ровно они)."""
    return fr[pd.to_datetime(fr["tp"]) <= LAST_B]


def m17_full_b(fr: pd.DataFrame) -> float:
    return PM.m17_window(reading_b(fr), "full")


def m17_test(fr: pd.DataFrame) -> float:
    """М17 теста 2019 (строки года даты прогноза 2019 отдельного прогона)."""
    return PM.m17_years(fr, [S.P.TEST_YEAR])


def m17_dev(fr: pd.DataFrame) -> float:
    return PM.m17_window(fr, "dev")


def deviations(full: dict, test: dict) -> dict:
    """{('F', h) | ('T', h): отклонение, %}."""
    return PM.deviations(full, test)


def dist(full: dict, test: dict) -> float:
    return PM.dist(full, test)


def planka(d: float, d_b: float):
    """Достигнутая планка 0 / 1 / 2 или None («нет»); `d`, `d_b` — в процентах (п.п.)."""
    if d > BANDS[0] + EPS_BAND or d_b > BANDS[0] + EPS_BAND:
        return None
    return 2 if d <= BANDS[2] + EPS_BAND else 1 if d <= BANDS[1] + EPS_BAND else 0


def planka_text(b) -> str:
    return "нет" if b is None else str(b)


def within(devs, limit: float) -> bool:
    """Все отклонения (проценты) по модулю не больше limit (граница включается)."""
    return all(abs(v) <= limit + EPS_BAND for v in devs)
