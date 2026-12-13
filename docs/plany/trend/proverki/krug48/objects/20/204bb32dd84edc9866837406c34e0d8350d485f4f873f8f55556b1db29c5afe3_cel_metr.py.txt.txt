"""Т-004, Л19: из баровых позиций — дневной ряд, портфель из 17 бумаг, шесть показателей, отставания, мера, K, допуск.

Исполнение (состояние s[t] — на закрытии бара t, p[t+1] = s[t] — позиция, удерживаемая в баре t+1):
- close: позиция с закрытия бара сигнала; доходность бара t+1 = s[t]·ln(C[t+1]/C[t]).
- next: позиция с открытия бара t+1; доходность бара t+1 = s[t−1]·ln(O[t+1]/C[t]) (разрыв закрытие→открытие — у прежней позиции)
  + s[t]·ln(C[t+1]/O[t+1]) (первый бар позиции — от открытия до закрытия).
Комиссия 0,05 % × |Δp| на уровне баров (переворот = 2). День: доходность — сумма баров; позиция — среднее по барам; вход — из нуля по барам.
Шесть показателей — определения `a_itog_lib` (compute_per_ticker_stats: среднее по бумагам); Шарп — избыточный, портфель с равными весами 1/17,
формула stage5c (total = net + (1−E)⁺·rf·cd − (E−1)⁺·(rf+0,02)/365; excess = total − rf·cd; Шарп = mean(excess)·√252/std(total, ddof=1)), округление до 0,001.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_itog_lib as AI  # noqa: E402
import cel_dannye as D  # noqa: E402

COMM = 0.0005
IND = AI.IND                                     # sharpe, ret, expo, tpy, dd, wr
TARGETS = AI.PRINTED
LAG_KEYS = ("sharpe", "ret", "dd", "wr")         # четыре показателя меры; экспозиция и сделки — справочно
NT = 17


@dataclass
class Wide:
    """Дата × бумага (17): P — позиция дня, G — доходность дня (валовая), C — комиссия дня, Ct — комиссия для показателей по бумаге,
    E — входы дня (None — считать по P), M — бумага есть в этот день."""
    dates: np.ndarray
    P: np.ndarray
    G: np.ndarray
    C: np.ndarray
    Ct: np.ndarray
    E: np.ndarray | None
    M: np.ndarray
    scale: float = 1.0       # круг 3: позиции умножены на scale = 17/N (веса 1/N); просадка бумаги — по единичной позиции (P/scale), остальные показатели — с весами


def div_extra(div, rc, ro, p, pp, s):
    """Добавка дивиденда (после налога, руб. на акцию; `div` — на первом баре дня отсечки) к логарифмической доходности бара. Получает тот, кто держал бумагу через гэп отсечки, то есть
    на закрытии последнего дня с дивидендом: при исполнении `close` — позиция p бара (состояние прошлого бара), при `next` — позиция pp (она держит гэп закрытие→открытие). Вошедший
    в день отсечки (состояние s этого бара) дивиденд не получает. Цена, с которой считается доля, — закрытие бара (close) и открытие бара (next): вместе с ценой дивиденд добавляется к ней."""
    return p * np.log1p(div / rc), pp * np.log1p(div / ro)


def bar_series(b, s, comm=COMM):
    """Баровые позиции s (состояние на закрытии; круг 2 — вещественные: 0,5 при частичном выходе, k = 17/N при весах 1/N) → дневные массивы по дням бумаги:
    pos, g_close, g_next, cost, entries. Комиссия — за |Δ позиции| на уровне баров, в том числе за частичный выход."""
    n = len(b.c)
    rc, ro = (b.c if b.rc is None else b.rc), (b.o if b.ro is None else b.ro)          # круг 9: сигнал — на скорректированном ряду, доходность — на реальных ценах
    s = s if b.cm is None else s * b.cm
    p = np.zeros(n)
    p[1:] = s[:-1]
    pp = np.zeros(n)
    pp[2:] = s[:-2]
    if b.xc is not None:
        pp[1:] = pp[1:] * (1.0 - b.xc[:-1])                                              # закрытие по последнему бару: через ночь и гэп позиции нет и при исполнении `next`
    lr = np.zeros(n)
    lr[1:] = np.log(rc[1:] / rc[:-1])
    gap = np.zeros(n)
    gap[1:] = np.log(ro[1:] / rc[:-1])
    g_close = p * lr
    g_next = pp * gap + p * np.log(rc / ro)
    if b.div is not None:
        ec, en = div_extra(b.div, rc, ro, p, pp, s)
        g_close, g_next = g_close + ec, g_next + en
    dp = np.abs(p - np.r_[0.0, p[:-1]])
    ent = np.zeros(n)
    ent[1:] = ((np.abs(p[1:]) > 0) & (np.abs(p[:-1]) == 0)) * np.abs(p[1:])     # вход из нуля; вес входа = |позиция| (круг 1: 1; круг 2: 1 либо k = 17/N)
    nd = len(b.days)
    cnt = np.bincount(b.didx, minlength=nd)
    f = lambda x: np.bincount(b.didx, weights=x, minlength=nd)  # noqa: E731
    return {"pos": f(p) / cnt, "g_close": f(g_close), "g_next": f(g_next), "cost": comm * f(dp), "entries": f(ent)}


def to_wide(market, tf, series, exec_):
    """series: {бумага: bar_series} → Wide на календаре таймфрейма (пропуск = 0, как в stage5c)."""
    cal = market.cal[tf]
    nd = len(cal)
    P, G, C, E = (np.zeros((nd, NT)) for _ in range(4))
    M = np.zeros((nd, NT), dtype=bool)
    for j, t in enumerate(D.TICKERS):
        if t not in series:
            continue
        ci = market.bars[tf][t].cal
        sr = series[t]
        P[ci, j], G[ci, j], C[ci, j], E[ci, j], M[ci, j] = sr["pos"], sr["g_" + exec_], sr["cost"], sr["entries"], True
    return Wide(dates=cal, P=P, G=G, C=C, Ct=C, E=E, M=M)


def wide_from_positions(pos, tickers, comm=COMM):
    """Дневные позиции диссертации (date, ticker, position, daily_gross_return; одна стратегия) → Wide. Комиссия портфеля — как в stage5c
    (по Δ позиции на объединённом календаре), по бумаге — по Δ её собственных строк."""
    dates = np.array(sorted(pos["date"].unique()), dtype="datetime64[D]")
    nd = len(dates)
    P, G, Ct = (np.zeros((nd, NT)) for _ in range(3))
    M = np.zeros((nd, NT), dtype=bool)
    for j, t in enumerate(tickers):
        g = pos[pos["ticker"] == t].sort_values("date")
        if not len(g):
            continue
        ci = np.searchsorted(dates, g["date"].values.astype("datetime64[D]"))
        P[ci, j], G[ci, j], M[ci, j] = g["position"].values, g["daily_gross_return"].values, True
        Ct[ci, j] = comm * np.abs(np.diff(g["position"].values, prepend=0.0))
    C = comm * np.abs(np.diff(P, axis=0, prepend=0.0))
    return Wide(dates=dates, P=P, G=G, C=C, Ct=Ct, E=None, M=M)


def rows_of(w, start, end):
    d = w.dates
    return (d >= np.datetime64(pd.Timestamp(start), "D")) & (d <= np.datetime64(pd.Timestamp(end), "D"))


def sharpe(w, rows, kr):
    """Избыточный Шарп портфеля 1/17 на днях окна `rows` (stage5c.run_part1 + compute_metrics); n < 30 — NaN."""
    dates = pd.DatetimeIndex(w.dates[rows])
    if len(dates) < 30:
        return float("nan")
    wt = np.full(NT, 1.0 / NT)
    net = (w.G[rows] - w.C[rows]) @ wt
    expo = np.abs(w.P[rows]) @ wt
    cd = AI.cal_days(dates)
    kra = kr.reindex(dates).ffill().bfill().values
    rf = kra / 365.0
    total = net + np.maximum(0.0, 1.0 - expo) * rf * cd - np.maximum(0.0, expo - 1.0) * (kra + 0.02) / 365.0
    excess = total - rf * cd
    sd = np.std(total, ddof=1)
    return round(float(np.mean(excess) * sqrt(252) / sd), 3) if sd > 1e-12 else 0.0


def ticker_rows(w, rows, tickers):
    """По каждой бумаге с ≥ 30 дней окна: `a_itog_lib.ticker_stats` на её собственных днях; сделки в год — по входам на уровне баров."""
    out = []
    for j, t in enumerate(tickers):
        m = rows & w.M[:, j]
        if m.sum() < 30:
            continue
        pos = w.P[m, j]
        gross = w.G[m, j] - w.Ct[m, j] + COMM * np.abs(np.diff(pos, prepend=0.0))     # net = gross − комиссия баров
        st = AI.ticker_stats(pos, gross)
        if w.scale != 1.0:                                                             # круг 3: просадка единичной позиции (как при весах 1/17)
            st["max_dd_pct"] = AI.ticker_stats(pos / w.scale, gross / w.scale)["max_dd_pct"]
        if w.E is not None:
            st["trades_yr"] = round(float(w.E[m, j][1:].sum()) / max(len(pos) / AI.BPY, 0.01), 1)
        out.append({"strategy": "X", "ticker": t, **st})
    return pd.DataFrame(out)


def dd_port(w, rows):
    """Просадка ПОРТФЕЛЯ (справочно, круги 3–4 с весами 1/N): позиции Wide уже умножены на scale = 17/N, дневная доходность портфеля = среднее по 17 бумагам (G − C);
    наибольшее падение накопленной суммы от прежнего максимума, % (знак минус) — та же формула, что у просадки бумаги (`a_itog_lib.ticker_stats`), но по ряду портфеля."""
    net = (w.G[rows] - w.C[rows]) @ np.full(NT, 1.0 / NT)
    if not len(net):
        return 0.0
    cum = np.cumsum(net)
    x = round(float(np.max(np.maximum.accumulate(cum) - cum)) * 100, 2)
    return -x if x else 0.0


def indicators(w, rows, kr, tickers):
    """Шесть показателей окна: sharpe, ret, expo, tpy, dd, wr (определения a_itog_lib; Шарп — `sharpe`)."""
    agg = AI.agg_indicators(ticker_rows(w, rows, tickers))["X"]
    out = {k: float(agg[k]) for k in IND[1:]}
    return {"sharpe": sharpe(w, rows, kr), **out}


def lags(strat, v):
    """Отставания от цели (карточка): Шарп, доходность, доля прибыльных — max(0; (цель − значение)/цель); просадка — max(0; (|значение| − |цель|)/|цель|)."""
    t = TARGETS[strat]
    out = {k: max(0.0, (t[k] - v[k]) / t[k]) for k in ("sharpe", "ret", "wr")}
    out["dd"] = max(0.0, (abs(v["dd"]) - abs(t["dd"])) / abs(t["dd"]))
    return out


def mera(strat, v):
    """Мера стратегии — наибольшее из четырёх отставаний (доля; ×100 — %)."""
    return max(lags(strat, v).values())


def planka(mera_pair, sh3, sh4):
    """Планки ворот: 0 — Шарп обеих > 0; 1 — мера ≤ 50 %; 2 — ≤ 20 %; 3 — ≤ 10 %; 4 — ≤ 5 %; 5 — мера = 0. Ступени накопительные; −1 — нет и нулевой."""
    if not (sh3 > 0 and sh4 > 0):
        return -1
    k = 0
    for i, lim in enumerate((0.50, 0.20, 0.10, 0.05), start=1):
        if mera_pair <= lim:
            k = i
    if mera_pair <= 1e-12:
        k = 5
    return k


def admitted(sh_close, sh_h1, sh_h2, sh_next):
    """Допуск: избыточный Шарп разработки > 0 в обеих половинах; при исполнении на следующем баре Шарп не падает более чем вдвое."""
    return bool(sh_h1 > 0 and sh_h2 > 0 and sh_close > 0 and sh_next >= 0.5 * sh_close)


def k_values(mera_by_name, neighbours_by_name):
    """K = среднее меры по самой точке и её соседям на один шаг по числовому параметру; меньше — лучше."""
    return {n: float(np.mean([mera_by_name[n]] + [mera_by_name[m] for m in nb])) for n, nb in neighbours_by_name.items()}
