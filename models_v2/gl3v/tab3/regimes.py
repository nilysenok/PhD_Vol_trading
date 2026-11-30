"""Блок В9: результаты по режимам волатильности. Определение — PROTOKOL.md разд. 4: терцили RV рынка прошлого дня, пороги по данным ≤ t (диагностика).

Точное определение (воспроизведение — `docs/otchety/gl3v/FIX/DEF7_V9.md`, метки по датам — `FIX/DEF7_V9_LABELS.csv`):
- Ряд h = 1 (общие ключи семи рядов, 39 236 строк): у строки дата d (момент прогноза), `rv` — цель, то есть RV сессии t⁺ (следующей за d).
- RV рынка `m[d]` = среднее по бумагам, присутствующим в ряду в строках предыдущей СЕССИИ календаря панели, их `rv` (то есть RV сессии d: известна на закрытии d); у первой даты и у даты после пропуска сессии в ряду — NaN (DEF8 п. 2; на реальном ряду h = 1 пропусков нет, тест `tests/test_gl3v_def8_regimes.py`).
- Пороги дня d: q1, q2 = `np.quantile(m[≤ d, конечные], (1/3, 2/3))`, линейная интерполяция, окно расширяющееся, значение дня d входит в своё окно.
- Режим: 0 «низкий» — m[d] ≤ q1; 2 «высокий» — m[d] > q2; иначе 1 «средний»; −1 «не определён» — m[d] не конечно или в окне меньше `MIN_PAST` = 250 конечных значений.
- Режим один на дату для всех h (метки из ряда h = 1); строка ряда h получает режим своей даты d; даты, которых нет в ряду h = 1, — «не определён».
- Значение в таблице — М17 в режиме: по каждой из 17 бумаг среднее QLIKE по строкам режима за все годы 2017–2025, затем равновзвешенное среднее по бумагам."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import m17
from . import spec

MIN_PAST = 250  # дней истории RV рынка до первого режима (≈ год); раньше — «не определён», в таблицу не входит
NAMES = ("низкий", "средний", "высокий")


def day_regimes(m: np.ndarray, min_past: int = MIN_PAST) -> np.ndarray:
    """Режим каждой даты: 0/1/2 — терциль RV рынка дня относительно значений до этой даты включительно (известны на закрытии), −1 — не определён.
    `m[i]` — RV рынка последнего известного дня на дату i (NaN — нет). Пороги дня i — только по m[:i + 1]."""
    out = np.full(len(m), -1, dtype=int)
    for i in range(len(m)):
        past = m[: i + 1]
        past = past[np.isfinite(past)]
        if not np.isfinite(m[i]) or len(past) < min_past:
            continue
        q1, q2 = np.quantile(past, (1 / 3, 2 / 3))
        out[i] = 0 if m[i] <= q1 else (2 if m[i] > q2 else 1)
    return out


def session_calendar() -> np.ndarray:
    """Календарь сессий панели (даты признаков диссертации, любая бумага): отсортированные уникальные даты."""
    from ..common import data  # noqa: PLC0415

    return np.sort(pd.to_datetime(pd.read_parquet(data.FEATURES_DISS, columns=["date"])["date"]).unique())


def market_rv(keys: pd.DataFrame, sessions=None) -> pd.Series:
    """RV рынка дня d (известна на закрытии d): среднее по бумагам цели h = 1 строк ПРЕДЫДУЩЕЙ СЕССИИ календаря (цель строки d′ — RV следующей сессии). Индекс — дата ряда.
    Если предыдущей сессии нет в ряду (пропуск), RV известной сессии неизвестна — NaN; брать более раннюю дату ряда нельзя (DEF8 п. 2). `sessions` — календарь сессий (по умолчанию панель)."""
    g = keys.groupby("date")["rv"].mean().sort_index()
    cal = pd.DatetimeIndex(session_calendar() if sessions is None else sessions)
    cal = cal[(cal >= g.index[0]) & (cal <= g.index[-1])].union(g.index)  # дата с строками в ряду — сессия по определению
    return g.reindex(cal).shift(1).reindex(g.index)


def labels(keys1: pd.DataFrame) -> pd.Series:
    """Режим по датам из ряда h = 1 (дневной RV есть только у него); индекс — дата."""
    m = market_rv(keys1)
    return pd.Series(day_regimes(m.to_numpy(float)), index=m.index)


def labels_table(keys1: pd.DataFrame) -> pd.DataFrame:
    """Таблица меток для воспроизведения: date, m (RV рынка), n_past, q1, q2, regime; пороги — те же, что в `day_regimes` (квантили по m[≤ d])."""
    m = market_rv(keys1)
    a = m.to_numpy(float)
    rows = []
    for i in range(len(a)):
        past = a[: i + 1]
        past = past[np.isfinite(past)]
        q = np.quantile(past, (1 / 3, 2 / 3)) if len(past) else (np.nan, np.nan)
        rows.append((len(past), q[0], q[1]))
    t = pd.DataFrame(rows, columns=["n_past", "q1", "q2"], index=m.index)
    t.insert(0, "m", m.to_numpy())
    t["regime"] = day_regimes(a)
    return t.rename_axis("date").reset_index()


def by_regime(res: dict) -> tuple:
    """({h: {модель: [М17 в режиме 0, 1, 2]}}, {h: [число строк в режимах 0, 1, 2, не определён]}); М17 — среднее по 17 бумагам средней потери бумаги в режиме."""
    lab = labels(res[1]["keys"])
    tab, cnt = {}, {}
    for h in spec.HS:
        keys = res[h]["keys"]
        reg = keys["date"].map(lab).fillna(-1).astype(int).to_numpy()
        cnt[h] = [int((reg == k).sum()) for k in (0, 1, 2, -1)]
        tab[h] = {}
        for m, loss in res[h]["ql_rows"].items():
            L = keys.assign(a=np.asarray(loss))
            tab[h][m] = [float(m17.m17(m17.per_ticker(L[reg == k], ["a"], spec.YEARS))["a"]) for k in (0, 1, 2)]
    return tab, cnt
