"""Т-004, Л22: отбор бумаг круга 4 (CEL_KARTOCHKA.md, «Круг 4»). Только прошлое: отбор периода делается в первую сессию периода (месяц — семейства M, N, O, P; календарная неделя,
понедельник — первый день, — семейство Q) по данным ДО предыдущей сессии включительно (`before` — последний день строго раньше первой сессии периода); бары периода отбор не видят.

M, Q: N бумаг с наибольшей доходностью (логарифм C[i]/C[i−Lm]) за Lm сессий; Lm {63, 126, 252}; нет Lm+1 закрытий — бумага не участвует; остальные в периоде вне рынка.
N (двойной моментум): те же N сильнейших за 126 сессий, но бумага берётся, только если её доходность за 252 сессии выше накопленной за те же даты ключевой ставки (как J круга 3,
  `cel_strat3.momentum_flags`); не прошедшая бумага НЕ заменяется следующей по рангу — её доля 1/N остаётся в деньгах.
O: N бумаг с наибольшей суммой дневных доходностей самой стратегии (нефильтрованное по отбору состояние бумаги с её фильтром, g_close − комиссия) за 252 сессии до предыдущей;
  история короче окна — окно усекается до имеющейся (как «прибыльные на окне»); нет ни одной завершённой сессии или нет ряда — бумага не участвует; РАВЕНСТВО (в том числе нулевые суммы
  бумаг, не бывших в рынке) — по порядку списка бумаг (`D.TICKERS`, устойчивая сортировка); нулевая и отрицательная сумма не исключают бумагу (порог «прибыльная» — только в P).
P: N сильнейших за 126 сессий, из них торгуются только «прибыльные на окне 252» (сумма доходностей стратегии по бумаге после комиссии за 252 сессии > 0); доля непрошедших — в деньгах.
Веса 1/N (k = 17/N к позиции отобранной бумаги в «среднем по 17»); сумма весов ≤ 1.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_strat3 as S3  # noqa: E402

ABS_WIN = 252          # окно абсолютного моментума (N), оценки стратегии (O) и «прибыльных» (P)
MOM_WIN = 126          # окно моментума в N, P (в M, Q — Lm точки)


def period_key(days, per):
    """Ключ периода по дням: 'M' — календарный месяц; 'W' — календарная неделя с понедельником (ISO; 1970-01-01 — четверг, поэтому сдвиг на 3 дня)."""
    d = np.asarray(days).astype("datetime64[D]")
    return (d.astype(np.int64) + 3) // 7 if per == "W" else d.astype("datetime64[M]").astype(np.int64)


def first_sessions(cal, per):
    """{ключ периода: первая сессия периода} по календарю дней (объединение дней бумаг)."""
    k = period_key(cal, per)
    first = np.r_[True, k[1:] != k[:-1]]
    return dict(zip(k[first], cal[first]))


def before(days, day):
    """Индекс последнего дня строго раньше `day` (−1, если нет): отбор не видит ни первую сессию периода, ни бары периода."""
    return int(np.searchsorted(days, day, side="left")) - 1


def mom_scores(mk, f, win):
    """Логарифм C[i]/C[i−win] по 17 бумагам (i = последний день до f); нет win+1 закрытий — −inf."""
    r = np.full(M.NT, -np.inf)
    for j, t in enumerate(D.TICKERS):
        b = mk.bars["D"].get(t)
        if b is None:
            continue
        i = before(b.days, f)
        if i >= win:
            r[j] = np.log(b.c[i] / b.c[i - win])
    return r


def top_mask(score, n):
    """N бумаг с наибольшим счётом (равенство — по порядку списка); −inf не отбирается."""
    order = np.argsort(-score, kind="stable")[:n]
    sel = np.zeros(M.NT, bool)
    sel[order[np.isfinite(score[order])]] = True
    return sel


def abs_flags(mk, win=ABS_WIN):
    """{бумага: булев массив по сессиям}: доходность за win сессий выше накопленной ставки (значение сессии i — по закрытиям до i включительно)."""
    return {t: S3.momentum_flags(mk, t, win)[0] for t in mk.bars["D"]}


def abs_pass(mk, f, flags):
    """Бумага проходит абсолютный фильтр на первой сессии периода f: флаг последней завершённой сессии до f."""
    out = np.zeros(M.NT, bool)
    for j, t in enumerate(D.TICKERS):
        if t in flags:
            i = before(mk.bars["D"][t].days, f)
            out[j] = i >= 0 and bool(flags[t][i])
    return out


def combine_abs(score, ok, n):
    """N: сначала N сильнейших по моментуму, потом абсолютный фильтр; непрошедшая НЕ заменяется следующей по рангу (её доля остаётся в деньгах)."""
    return top_mask(score, n) & ok


def strat_scores(nets, f, win=ABS_WIN):
    """Сумма дневных доходностей стратегии после комиссии (nets[бумага] = (дни, net)) за win сессий до предыдущей; нет завершённой сессии или ряда — −inf."""
    r = np.full(M.NT, -np.inf)
    for j, t in enumerate(D.TICKERS):
        if t in nets:
            days, net = nets[t]
            i = before(days, f)
            if i >= 0:
                r[j] = float(net[max(0, i - win + 1):i + 1].sum())
    return r


def prof_pass(nets, f, win=ABS_WIN):
    """Бумага «прибыльная на окне»: сумма доходностей стратегии после комиссии за win сессий до предыдущей строго больше нуля."""
    s = strat_scores(nets, f, win)
    return np.isfinite(s) & (s > 0.0)


def select4(mk, pt, nets=None):
    """{ключ периода: булев вектор 17} — бумаги, торгуемые в периоде точки круга 4 (`pt.sel`: M, N, O, P, Q; `pt.lm`, `pt.per`, N = `pt.o('top')`). nets — для O и P."""
    n, flags = pt.o("top"), (abs_flags(mk) if pt.sel == "N" else None)
    out = {}
    for key, f in first_sessions(mk.cal["D"], pt.per).items():
        if pt.sel in ("M", "Q"):
            out[key] = top_mask(mom_scores(mk, f, pt.lm), n)
        elif pt.sel == "N":
            out[key] = combine_abs(mom_scores(mk, f, MOM_WIN), abs_pass(mk, f, flags), n)
        elif pt.sel == "O":
            out[key] = top_mask(strat_scores(nets, f), n)
        else:
            out[key] = top_mask(mom_scores(mk, f, MOM_WIN), n) & prof_pass(nets, f)
    return out


def bar_mask(b, sel, j, per):
    """Булева маска баров бумаги j: бумага отобрана в периоде бара (период без отбора — не отобрана)."""
    u, inv = np.unique(period_key(b.day, per), return_inverse=True)
    return np.array([bool(sel[x][j]) if x in sel else False for x in u])[inv]


def nets_of(mk, pt, st):
    """{бумага: (дни, доходность дня после комиссии)} по состояниям st (до отбора) — вход для O и P."""
    out = {}
    for t, s in st.items():
        sr = M.bar_series(mk.bars[pt.tf][t], s)
        out[t] = (mk.bars[pt.tf][t].days, sr["g_close"] - sr["cost"])
    return out


def selected4(mk, pt, st):
    """Позиции точки круга 4: состояние × маска отбора × k (k = 17/N, веса 1/N). Возвращает (позиции {бумага: массив}, отбор периода)."""
    nets = nets_of(mk, pt, st) if pt.sel in ("O", "P") else None
    sel = select4(mk, pt, nets)
    k = R2.weight_k(pt.o("top"), pt.wts)
    return {t: s * bar_mask(mk.bars[pt.tf][t], sel, D.TICKERS.index(t), pt.per) * k for t, s in st.items()}, sel


def shares(sel, per, start, end):
    """Доля периодов окна [start, end] (по ключам), в которых бумага торгуется: {бумага: доля}, число периодов."""
    k0, k1 = int(period_key(np.array([start], "datetime64[D]"), per)[0]), int(period_key(np.array([end], "datetime64[D]"), per)[0])
    keys = [k for k in sel if k0 <= k <= k1]
    if not keys:
        return {}, 0
    return {t: float(np.mean([bool(sel[k][j]) for k in keys])) for j, t in enumerate(D.TICKERS)}, len(keys)
