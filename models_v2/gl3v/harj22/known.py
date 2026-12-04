"""Известный ответ на синтетике (`--check-known`): ручной расчёт на дробях (`m17._syn`, `m17._exact`), детерминизм и ширина бутстрапа.

Функции принимают подмену реализации (`impl`, `resample_fn`) — так тесты проверяют, что мутанты («по годам выдано за по бумагам», «блок 1»,
«выборка бумаг вместо дат», делитель 17 в LOTO, не тот год) ловятся: возвращённый список замечаний непуст.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import m17
from . import bootm, meas, spec

YEARS = (2019, 2020, 2022)


def syn_L() -> tuple:
    """(L с date, ticker, year, a; строки дробей). Число строк зависит от бумаги и года (у T16 в 2020 — одна): М17, пул и М17_y различны."""
    rows = m17._syn(YEARS)
    L = pd.DataFrame({"ticker": [r[0] for r in rows], "year": [r[1] for r in rows], "a": [float(r[2]) for r in rows]})
    L["date"] = pd.to_datetime(L["year"].astype(str) + "-01-01") + pd.to_timedelta(L.groupby(["ticker", "year"]).cumcount(), unit="D")
    return L, rows


def _close(a, b) -> bool:
    return abs(float(a) - float(b)) < 1e-12


def run(impl: dict | None = None) -> list:
    """Замечания (пусто — всё совпало с ручным расчётом): q_i, LOTO (делитель 16), без каждого года, два усреднения по годам, окна, граница цели."""
    f = {"tickers_q": meas.tickers_q, "loto": meas.loto, "without_year": meas.without_year, "yearly": meas.yearly, "totals": meas.yearly_totals,
         "windows": meas.windows, "lose": meas.lose, **(impl or {})}
    L, rows = syn_L()
    Q, M, D2, D1 = m17._exact(rows, YEARS)
    bad = []
    q = f["tickers_q"](L, YEARS)
    if not all(_close(q[t], Q[t]) for t in Q):
        bad.append("q_i не равны ручному расчёту")
    S = sum(Q.values())
    lo = f["loto"](q)
    if not all(_close(lo[t], (S - Q[t]) / 16) for t in Q):
        bad.append("LOTO: делитель не 16 или исключена не та бумага")
    wy = f["without_year"](L, YEARS)
    if not all(_close(wy[y], m17._exact(rows, [x for x in YEARS if x != y])[1]) for y in YEARS):
        bad.append("без года: значения не равны ручному расчёту")
    yy, tt = f["yearly"](L, YEARS), f["totals"](L, YEARS)
    pooled = {y: float(sum(r[2] for r in rows if r[1] == y) / sum(1 for r in rows if r[1] == y)) for y in YEARS}
    if not all(_close(yy.loc[y, "pooled"], pooled[y]) and _close(yy.loc[y, "m17y"], m17._exact(rows, (y,))[1]) for y in YEARS):
        bad.append("годовые значения: «по годам» (пул) или «по бумагам» (М17_y) не равны ручному расчёту")
    if not (_close(tt["d1"], D1) and _close(tt["mean_pooled"], D1) and _close(tt["m17_full"], M)
            and _close(tt["mean_m17y"], np.mean([float(m17._exact(rows, (y,))[1]) for y in YEARS]))):
        bad.append("итоги усреднений не равны ручному расчёту")
    if min(abs(float(M) - float(D1)), abs(tt["mean_m17y"] - float(D1)), abs(tt["mean_m17y"] - float(M))) < 1e-4:
        bad.append("синтетика не различает М17, D1 и среднее М17_y (проверка слепа)")
    wins = ((2019, 2020), (2020, 2022))
    if not all(_close(w["m17"], m17._exact(rows, [y for y in YEARS if a <= y <= b])[1]) for w, (a, b) in zip(f["windows"](L, wins), wins)):
        bad.append("окна: М17 не равен ручному расчёту")
    if f["lose"](spec.GOAL) or not f["lose"](spec.GOAL + 1e-9):
        bad.append("граница цели: ровно цель не теряет, строго выше — теряет")
    return bad


def boot_syn(T: int = 1500, phi: float = 0.9, sig_e: float = 0.1, seed: int = 7) -> tuple:
    """Общий для всех бумаг AR(1)-фактор + независимый шум: известная долгосрочная дисперсия среднего σ_e²/(1−φ)²/T."""
    rng = np.random.default_rng(seed)
    e = rng.normal(0, sig_e, T)
    x = np.zeros(T)
    for t in range(1, T):
        x[t] = phi * x[t - 1] + e[t]
    dates = pd.bdate_range("2019-01-01", periods=T)
    L = pd.DataFrame({"date": np.tile(dates, 17), "ticker": np.repeat([f"T{k:02d}" for k in range(17)], T),
                      "a": (1.0 + np.tile(x, 17) + rng.normal(0, 0.3, 17 * T))})
    L["year"] = L["date"].dt.year
    return L, float(np.sqrt(sig_e**2 / (1 - phi) ** 2 / T))


def boot_check(resample_fn=None, B: int = 600) -> list:
    """Детерминизм по seed; sd М17* лежит около теоретической (стационарный блок 44 с зависимым фактором); iid-блок 1 и выборка бумаг дают в разы меньше."""
    L, se = boot_syn()
    bad = []
    a, b = (bootm.m17_star(L, 22, 40, 5, resample_fn) for _ in range(2))
    c = bootm.m17_star(L, 22, 40, 6, resample_fn)
    if not np.array_equal(a, b) or np.array_equal(a, c):
        bad.append("детерминизм по seed: тот же seed обязан давать те же выборки, другой — другие")
    sd = float(np.std(bootm.m17_star(L, 22, B, 11, resample_fn), ddof=1))
    if not 0.7 * se <= sd <= 1.3 * se:
        bad.append(f"sd М17* {sd:.5f} вне [0,7; 1,3]× теоретической {se:.5f}: блок или единица выборки не те")
    return bad
