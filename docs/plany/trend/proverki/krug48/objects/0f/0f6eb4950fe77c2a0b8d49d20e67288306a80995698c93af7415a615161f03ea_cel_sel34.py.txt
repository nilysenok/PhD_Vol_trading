"""Т-009, Л66: правила круга 34 (CEL_KARTOCHKA.md, «Круг 34 — сетка разработки», объявлена 09.12.2026 до счёта) — только S4, основа S4x (`…+hDN50+ch126a63top3wS50+dv`). Остальное — прежнее: три места по рангу
`cel_sel25`, пересмотр в первую сессию месяца. Плеча нет: сумма весов на любом баре ≤ 1 (`cel_sel12.check_leverage`). Только прошлое: ранг, условие `a63`, корреляции — по данным ДО первой сессии периода
(последняя завершённая сессия строго раньше); состояние дня — по барам до закрытия дня включительно, исполнение — как у основы.

rs (Г75, DA). Полоса Supertrend (P; 3) — на дневных барах отношения: open / high / low / close бумаги за день, делённые на закрытие IMOEX ТОГО ЖЕ дня (нет закрытия индекса на день бумаги — последнее известное, не
  будущее; `ratio_bars`). Канал Дончиана H1 N = 50 — по цене бумаги, соединение `hDN`, фильтр рынка `mf100e50`, `xd`, неполный вход — как у основы с дневной полосой (`cel_sel31`, `cel_sel33.finish`).
wkR (Г76, DB). В первую сессию каждой календарной недели (ISO), кроме первой сессии месяца (пересмотра), бумага, занимающая место (первые n по рангу `ch126` месяца, прошедшие `a63`), теряет его, если её место
  в ранге `ch126` среди всех бумаг по прошлую сессию (без условия `a63`) ниже R-го (номер больше R; бумаги нет в ранге — тоже); потеря — с первого бара этой сессии; место пустует до пересмотра месяца (не
  заменяется следующей по рангу, не возвращается, даже если ранг восстановился).
ncC (Г77, DC). На пересмотре месяца бумаги, прошедшие `a63`, перебираются по порядку ранга `ch126`; бумага сажается, если корреляция Пирсона её дневных доходностей (закрытие к закрытию) за 126 сессий по прошлую
  включительно с КАЖДОЙ уже посаженной на этом пересмотре бумагой не выше C; иначе пропускается; мест n = 3; подходящих меньше трёх — места пустуют. Корреляция по парным наблюдениям (общие дни, не меньше 30);
  не определена — бумагу не блокирует. Непрошедшая `a63` бумага из первой тройки здесь заменяется следующей (прочтение задания: перебор идёт по прошедшим `a63`)."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel11 as S11  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel14 as S14  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel31 as S31  # noqa: E402
import cel_sel33 as S33  # noqa: E402
import cel_strat2 as S2  # noqa: E402

CORR_WIN, CORR_MIN = 126, 30
YEARS = 7.0                                                                     # 2015–2021


# ───────────── rs ─────────────
def ratio_bars(b, mdates, mclose):
    """(бары отношения, k): o, h, l, c бумаги / закрытие индекса того же дня; нет закрытия индекса на день бара — последнее известное; k — число первых баров, раньше первого дня индекса (в отношение не входят)."""
    j = np.searchsorted(mdates, b.day, side="right") - 1
    k = int((j < 0).sum())
    ix = np.asarray(mclose, float)[j[k:]]
    return replace(b, o=b.o[k:] / ix, h=b.h[k:] / ix, l=b.l[k:] / ix, c=b.c[k:] / ix, day=b.day[k:], didx=b.didx[k:]), k


def rs_band(b, mdates, mclose, p, m):
    """Состояние Supertrend (p; m) на барах отношения (bool по дневным барам; позиция после закрытия бара) — тем же кодом, что у дневных основ (`cel_run2.state_ticker`); до первого дня индекса — нет позиции."""
    rb, k = ratio_bars(b, mdates, mclose)
    ent, hold = S2.s4_arrays(rb, p, m, 1)
    return np.r_[np.zeros(k, bool), S2.run_engine(ent, hold, rb.c, None, rb.didx, None, 0, 0, 0) > 0]


def idx_gaps(mk):
    """Дни бумаг на дневных барах: (всего, раньше первого дня индекса — отношения нет, после него без закрытия индекса — берётся последнее известное)."""
    md = mk.ref["idx"][0]
    days = np.unique(np.concatenate([b.days for b in mk.bars["D"].values()]))
    return len(days), int((days < md[0]).sum()), int(((days >= md[0]) & ~np.isin(days, md)).sum())


def raw_states34(mk, pt):
    """{бумага: (полоса отношения bool по барам, канал цены bool по барам)}: фильтр рынка `mf` (режим `e`) — к обоим, как у `cel_sel31.raw_states`."""
    md, mc, out = mk.ref["idx"][0], mk.ref["idx"][1], {}
    for t, b in mk.bars[pt.tf].items():
        s, ch = rs_band(b, md, mc, pt.a, pt.b).astype(float), S14.donchian_on(mk, pt, t, b).astype(float)
        if pt.mf:
            fl = S12.flag_of(mk, pt, pt.mf[0], t)
            s, ch = S11.mf_apply(s, fl, "e"), S11.mf_apply(ch, fl, "e")
        out[t] = (s > 0, ch > 0)
    return out


def states34(mk, pt, cache=None):
    """{бумага: (сигнал bool по барам, множитель по барам)} точек `rs`: соединение `hDN` полосы отношения и канала цены, затем `xd`, правило состояния и неполный вход (`cel_sel33.finish`)."""
    assert pt.rs and pt.ag == "hDN" and pt.dn, "круг 34: rs, hDN и канал dn"
    return {t: S33.finish(mk, pt, t, mk.bars[pt.tf][t], S31.hdn_state(band, chan).astype(float)) for t, (band, chan) in raw_states34(mk, pt).items()}


# ───────────── wkR ─────────────
def wk_lost(days, mi, seat, weekly, monthly, rank_of, r):
    """(lost [бары × 17] bool — место потеряно с этого бара; events [(день, бумага)]): days — дни баров (по возрастанию), mi — номер месяца пересмотра бара, seat [месяцы × 17] — бумаги, занимающие место, weekly /
    monthly — множества первых сессий недель / месяцев, rank_of(день) — бумаги по рангу на день (лучшая первой; по данным до дня). В первую сессию недели (не месяца) бумага на месте с номером в ранге больше r
    теряет его до смены месяца."""
    days = np.asarray(days).astype("datetime64[D]")
    ud, first, inv = np.unique(days, return_index=True, return_inverse=True)
    lost, prev, rows, events = np.zeros(seat.shape[1], bool), -1, [], []
    for u, g0 in zip(ud, first):
        m = int(mi[g0])
        if m != prev:
            lost[:], prev = False, m
        if u in weekly and u not in monthly:
            place = {j: k + 1 for k, j in enumerate(rank_of(u))}
            for j in np.flatnonzero(seat[m] & ~lost):
                if place.get(int(j), 10 ** 9) > r:
                    lost[j] = True
                    events.append((u, int(j)))
        rows.append(lost.copy())
    return np.array(rows)[inv.reshape(-1)], events


def wk_inputs(mk, pt, grid, order, ok):
    """(seat [месяцы × 17], weekly, monthly, rank_of) для `wk_lost` по рынку и точке."""
    from cel_sel25 import scores25
    cal, n = mk.cal["D"], pt.o("top")
    seat = np.zeros(order.shape, bool)
    for m, row in enumerate(order):
        seat[m, row[:n][row[:n] >= 0]] = True
    weekly, monthly = set(SEL4.first_sessions(cal, "W").values()), set(S16.first_sessions16(cal, "M").values())
    return seat & ok, weekly, monthly, lambda d: S16.ranking(scores25(mk, pt, d))


def wk_allowed(mk, pt, grid, mi, order, ok):
    """bool [бары × 17]: бумага может занимать место (не потеряла его при недельной проверке `wkR`)."""
    seat, weekly, monthly, rank_of = wk_inputs(mk, pt, grid, order, ok)
    return ~wk_lost((grid // 64).astype("datetime64[D]"), mi, seat, weekly, monthly, rank_of, pt.wk)[0]


def wk_stats(mk, pt, start=D.EVAL_START):
    """Статистика недельной проверки за период оценки: wk_checks — число проверок, wk_events — потерь места (бумага × неделя), wk_per_year — потерь в год, wk_share — доля проверок с потерей."""
    from cel_sel25 import ranks25
    grid = mk.cal["D"].astype("datetime64[D]").astype(np.int64) * 64
    order, mi, ok, _ = ranks25(mk, pt, grid)
    seat, weekly, monthly, rank_of = wk_inputs(mk, pt, grid, order, ok)
    _, ev = wk_lost((grid // 64).astype("datetime64[D]"), mi, seat, weekly, monthly, rank_of, pt.wk)
    s0 = np.datetime64(start.date())
    days = np.unique([d for d in (weekly - monthly) if d >= s0])
    hit = {d for d, _ in ev if d >= s0}
    n_ev = sum(1 for d, _ in ev if d >= s0)
    return {"wk_checks": int(len(days)), "wk_events": n_ev, "wk_per_year": n_ev / YEARS, "wk_share": len(hit) / len(days) if len(days) else 0.0}


# ───────────── ncC ─────────────
def corr_matrix(mk, f, win=CORR_WIN, minp=CORR_MIN):
    """Корреляции Пирсона [17 × 17] дневных доходностей закрытие к закрытию за win последних сессий строго раньше дня f (календарь рынка; парные наблюдения, не меньше minp; нет бумаги или данных — NaN)."""
    cal = mk.cal["D"]
    dates = cal[cal < f][-(win + 1):]
    if len(dates) < 2:
        return np.full((M.NT, M.NT), np.nan)
    cols = {}
    for j, t in enumerate(D.TICKERS):
        b = mk.bars["D"].get(t)
        cols[j] = pd.Series(b.c, index=b.days).reindex(dates).pct_change(fill_method=None).iloc[1:].values if b is not None else np.full(len(dates) - 1, np.nan)
    return pd.DataFrame(cols).corr(min_periods=minp).values


def pick_uncorrelated(order, ok, cm, c, n):
    """(посаженные, число пропущенных по корреляции): бумаги из order, прошедшие ok, по порядку; сажается, если корреляция с каждой посаженной не выше c (NaN не блокирует); до n бумаг."""
    chosen, skipped = [], 0
    for j in order:
        if not ok[j]:
            continue
        if any(cm[j, k] > c for k in chosen):
            skipped += 1
            continue
        chosen.append(int(j))
        if len(chosen) == n:
            break
    return chosen, skipped


def nc_pick(mk, pt, f, order, ok):
    """Места пересмотра f точки `ncC`: (посаженные, число пропущенных); матрица корреляций считается по данным до f."""
    return pick_uncorrelated(order, ok, corr_matrix(mk, f), pt.nc / 100.0, pt.o("top"))


def nc_stats(mk, pt, start=D.EVAL_START):
    """Статистика пересмотров периода оценки: nc_skip — доля пересмотров, где хотя бы одна бумага пропущена по корреляции; nc_skips — пропусков на пересмотр (среднее)."""
    from cel_sel25 import scores25
    flags, rows = SEL4.abs_flags(mk, pt.la), []
    for f in S16.first_sessions16(mk.cal["D"], "M").values():
        if f >= np.datetime64(start.date()):
            rows.append(nc_pick(mk, pt, f, S16.ranking(scores25(mk, pt, f)), SEL4.abs_pass(mk, f, flags))[1])
    return {"nc_skip": float(np.mean(np.array(rows) > 0)) if rows else 0.0, "nc_skips": float(np.mean(rows)) if rows else 0.0}


if __name__ == "__main__":
    cm = np.array([[1, 0.9, 0.2, 0.5], [0.9, 1, 0.1, 0.8], [0.2, 0.1, 1, 0.65], [0.5, 0.8, 0.65, 1]])
    assert pick_uncorrelated([0, 1, 2, 3], np.ones(4, bool), cm, 0.6, 3) == ([0, 2], 2) and M.NT == 17
    print("OK")
