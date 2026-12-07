"""K32a (К-034): основной ряд ставки — ключевая ставка Банка России по датам вступления в силу на всех датах 2014-06-01 … 2026-02-03.

Источник — `docs/plany/kontr/fakty/klyuchevaya_stavka.csv` (`data_vstupleniya`, `stavka_pct`). Значение действует с даты вступления включительно
(не с даты решения). Строки позже 2026-02-03 не читаются (отбрасываются до разбора значения). Правило rf_cd — прежнее:
rf_cd = kr_ann / 365 · календарные дни от предыдущей даты ряда `daty` (для первой — 1). Прежний ряд («потолок» К-004 + 21 % до 03.02.2026) —
`stavka_razrabotka.stavka(daty, ryad="prezhnij")`; здесь же — общие помощники столбцов «прежняя ставка» для ворот.
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from .. import stavka as _st

FAKT = Path(__file__).resolve().parents[3] / "docs" / "plany" / "kontr" / "fakty" / "klyuchevaya_stavka.csv"
KOLONKA_DATY = "data_vstupleniya"
PERVAYA_DATA = pd.Timestamp("2014-06-01")
POSLEDNYAYA_DATA = pd.Timestamp("2026-02-03")
SUFFIKS = "_prezhnyaya_stavka"
KOLONKI_PREZHNEJ = ["S1_sharpe_izbytochnyj", "S2_sharpe_izbytochnyj", "mera", "planka"]


def ryad(path=None):
    """Ключевая ставка (доля) по датам вступления: Series, индекс — дата вступления; строки с датой > 2026-02-03 не читаются."""
    daty, znach = [], []
    with open(path or FAKT, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = pd.Timestamp(r[KOLONKA_DATY])
            if d > POSLEDNYAYA_DATA:
                continue                                  # значение позже границы не разбирается
            daty.append(d)
            znach.append(float(r["stavka_pct"]) / 100.0)
    s = pd.Series(znach, index=pd.DatetimeIndex(daty)).sort_index()
    if s.index.has_duplicates or s.empty:
        raise _st.StavkaOtkaz("файл ключевой ставки: пусто или повторы дат вступления")
    return s


def stavka(daty, path=None):
    """(rf_cd, kr_ann) — две Series с индексом `daty` (возрастающие уникальные даты 2014-06-01 … 2026-02-03)."""
    idx = pd.DatetimeIndex(daty)
    if len(idx) and (not idx.is_monotonic_increasing or idx.has_duplicates):
        raise ValueError("daty: нужны возрастающие уникальные даты")
    if len(idx) and (idx.min() < PERVAYA_DATA or idx.max() > POSLEDNYAYA_DATA):
        raise _st.StavkaOtkaz(f"даты вне {PERVAYA_DATA.date()} … {POSLEDNYAYA_DATA.date()}")
    kr = pd.Series(_st.stavka_na_daty(ryad(path), idx) if len(idx) else np.array([]), index=idx)
    cd = _st.kalendarnye_dni(idx) if len(idx) else np.array([])
    rf = pd.Series(kr.values / 365.0 * cd, index=idx)
    return rf, kr


def dobavit_prezhnyuyu(stroki, stroki_prezh):
    """В строки таблицы ворот (`srezy.tablicy`) добавить столбцы `<имя>_prezhnyaya_stavka` из тех же строк на прежнем ряде (порядок строк одинаков)."""
    if len(stroki) != len(stroki_prezh):
        raise ValueError("строки основного и прежнего рядов не совпадают по числу")
    for x, y in zip(stroki, stroki_prezh):
        if (x["variant"], x["ispolnenie"], x["srez"]) != (y["variant"], y["ispolnenie"], y["srez"]):
            raise ValueError("строки основного и прежнего рядов не совпадают по ключу")
        x.update({k + SUFFIKS: y[k] for k in KOLONKI_PREZHNEJ})
    return stroki
