"""Лист К8-Л2: метрики пары (ступень, форма) в двух чтениях периода.

Чтение А (каноническое, карточка круга 8, п. 4): строка относится к году ДАТЫ прогноза; full — даты прогноза 2017–2025, rv цели > 0, цель известна (у строк конца декабря
2025 цель закрывается в январе 2026). Чтение Б (прежнее, `otchet_metrika.clean`): то же без строк с датой цели позже 31.12.2025. Тест 2019 — даты прогноза 2019 года (у А и Б
одинаков); dev — цель не позже 31.12.2021, годы 2017–2021 (не меняется). М17 — определение проекта (`common.m17`): среднее по 17 бумагам среднего QLIKE бумаги.

Чтение Б обязано совпасть с `otchet_metrika.pair_metrics` побитно (тест); тогда А − Б объясняется только добавленными строками. Потеря строки считается здесь (а не `evalq.align`),
чтобы отбор по rv > 0 и по году был виден в этом файле (мутанты теста). Прежние файлы пакета не меняются.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import evalq, m17

from . import ocenka
from .consts import CELLS

YEARS_FULL = tuple(range(2017, 2026))
YEARS_DEV = tuple(range(2017, 2022))
TEST_YEAR = 2019
TMAX_B = pd.Timestamp("2025-12-31")  # чтение Б: цель не позже
TMAX_DEV = pd.Timestamp("2021-12-31")
K14_DIR = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady")  # копия HAR-J: только чтение
READINGS = ("A", "B")


def k14_file(h: int) -> str:
    return f"HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h{h}.parquet"


def year_of(fr: pd.DataFrame) -> pd.Series:
    """Год строки — год ДАТЫ прогноза (не даты цели)."""
    return fr["date"].dt.year


def select(fr: pd.DataFrame, reading: str) -> pd.DataFrame:
    """Строки с известной целью (rv и tdate заданы), rv > 0; чтение Б — ещё и цель не позже 31.12.2025. Порядок и индекс не меняются."""
    ok = fr["rv"].notna() & fr["tdate"].notna() & (fr["rv"] > 0)
    if reading == "B":
        ok &= fr["tdate"] <= TMAX_B
    elif reading != "A":
        raise ValueError(f"чтение {reading!r}: ожидалось A или B")
    return fr[ok]


def mean_qlike(fr: pd.DataFrame, years) -> float:
    """М17: среднее по 17 бумагам среднего QLIKE бумаги за строки лет `years` (по году даты прогноза); не 17 бумаг или не конечная потеря — M17Refusal."""
    d = fr[year_of(fr).isin(list(years))].copy()
    d = d.sort_values(["date", "ticker"]).reset_index(drop=True)  # порядок строк как в `evalq.align`: сумма по бумаге — побитно та же
    d["loss"] = evalq.qlike(d["rv"].to_numpy(), d["f"].to_numpy())
    d["year"] = year_of(d)
    return float(m17.m17(m17.per_ticker(d, ["loss"], years))["loss"])


def metrics_frame(fr: pd.DataFrame) -> dict:
    """{full_a, full_b, t19, dev} по ряду прогноза формы (date, ticker, rv, f, tdate). Ряд с пустой целью допустим — такие строки не входят ни в одно чтение."""
    a, b = select(fr, "A"), select(fr, "B")
    dev = b[b["tdate"] <= TMAX_DEV]
    return {"full_a": mean_qlike(a, YEARS_FULL), "full_b": mean_qlike(b, YEARS_FULL), "t19": mean_qlike(a, [TEST_YEAR]),
            "dev": mean_qlike(dev, YEARS_DEV), "n_a": int(len(a)), "n_b": int(len(b))}


def read_rows_a(stage: str, h: int, root=CELLS, extra: pd.DataFrame | None = None) -> pd.DataFrame | None:
    """Строки прогноза ступени и h за якоря 2017–2025 БЕЗ отсечки по цели (None — окно неполно) плюс `extra` — строки с датой прогноза конца декабря 2025 (`st26_stroki`)."""
    rows = ocenka.read_stage(stage, h, YEARS_FULL, None, root)
    if rows is None or extra is None:
        return rows
    return pd.concat([rows, extra[rows.columns.intersection(extra.columns)]], ignore_index=True)


def form_series(rows: pd.DataFrame, forms=None) -> dict:
    """{форма: ряд (date, ticker, rv, f, tdate)}; формы — как `ocenka.form_frames` (регистрация ступеней и форм процесса — на вызывающем)."""
    fr = ocenka.form_frames(rows)
    out = {}
    for f in (forms or fr):
        d = fr[f].copy()
        d["tdate"] = rows["tdate"].to_numpy()
        out[f] = d
    return out


def pair_two_readings(rows: pd.DataFrame, forms=None) -> dict:
    """Метрики пары в двух чтениях по строкам прогноза ступени (с добавленными строками конца декабря 2025): {форма: {full_a, full_b, t19, dev, n_a, n_b}}."""
    return {f: metrics_frame(fr) for f, fr in form_series(rows, forms).items()}


def deviation(fact: float, target: float) -> float:
    """Отклонение от цели в процентах со знаком: (факт / цель − 1)·100."""
    return (fact / target - 1.0) * 100.0
