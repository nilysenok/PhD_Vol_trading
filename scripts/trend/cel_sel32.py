"""Т-009, Л64: правила круга 32 (CEL_KARTOCHKA.md, «Круг 32 — сетка разработки», объявлена 09.12.2026 до счёта) — только S4, основа S4x = `S4-H4-p40-m3-L-f0+mf100e50+hDN50+ch126a63top3wS50+dv`.
Остальное — прежнее: состояния S4 с правилом соединения (`cel_sel31.states31`), три места по рангу `cel_sel25` (`ch126`, `a63`, веса `wS50`), пересмотр в первую сессию месяца. Плеча нет: сумма весов на любом баре ≤ 1
(`cel_sel12.check_leverage` в счёте позиций). Только прошлое: состояние на баре — по данным до него включительно; ранг, условия и собственная доля — по данным ДО первой сессии периода пересмотра (`cel_sel4.before`).

xwK (Г69). Собственная доля бумаги на пересмотре f: среди дней бумаги (дневные сессии таймфрейма точки) с позицией единичного веса по сигналу основы (состояние `states22` точки, `hDN50` с фильтром рынка; без отбора,
  без весов и без множителя неполного входа) — доля дней, у которых результат дня положителен: (валовая доходность дня с дивидендом — комиссия дня) > 0, как в `wr_t` (`cel_metr.ticker_rows`: дни с |позицией| > 0);
  считается с начала данных по последнюю сессию строго до f. Бумага, у которой таких дней меньше 120, не исключается; из остальных исключаются K с наименьшей долей (равенство — порядок списка бумаг; если остальных меньше K —
  все они). Исключённая бумага не входит в ранг на этом пересмотре: оба значения составного ранга (`hh126`, доходность за 63 сессии) у неё −inf, места остальных считаются без неё (`cel_sel20.mean_places`).
  Второе прочтение (ранг считается по всем бумагам, затем исключённые вычёркиваются из списка) — не считалось.
hDN.M (Г71). Вход — на баре, где длинные и полоса, и канал N = 50; удержание — пока длинная полоса или канал N = M (канал M считается теми же функциями под тем же фильтром рынка, как канал N); выход — на баре,
  где не длинные ни полоса, ни канал M; новый вход — снова по полосе и каналу N = 50."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel15 as S15  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel20 as S20  # noqa: E402
import cel_sel24 as S24  # noqa: E402
import cel_sel31 as S31  # noqa: E402
import cel_sel12 as S12  # noqa: E402

MIN_DAYS = 120


# ───────────── hDN.M ─────────────
def hm_state(band, chan_n, chan_m):
    """hDN.M: вход — длинные полоса и канал N; держится, пока длинная полоса или канал M; bool по барам (бар i — по данным до него включительно)."""
    out, on = np.zeros(len(band), bool), False
    for i in range(len(band)):
        on = bool(band[i] or chan_m[i]) if on else bool(band[i] and chan_n[i])
        out[i] = on
    return out


def states32(mk, pt, cache=None):
    """{бумага: (сигнал bool по барам, множитель по барам)} точек с `pt.hm` = M: полоса и канал N — `cel_sel31.raw_states`, канал M — те же функции с окном M; затем `xd`, правило состояния и неполный вход, как у `states31`."""
    assert pt.hm and pt.dn, "круг 32: удержание по каналу M и вход по каналу N"
    out, raw_m = {}, S31.raw_states(mk, replace(pt, dn=pt.hm), cache)
    for t, (band, chan) in S31.raw_states(mk, pt, cache).items():
        b = mk.bars[pt.tf][t]
        s = hm_state(band, chan, raw_m[t][1]).astype(float)
        s = S16.rule_state(b, S15.xe_state(b, s, pt.xe) if pt.xe else s, pt)
        out[t] = (s > 0, S12.entry_mult(s, S12.flag_of(mk, pt, pt.e5[0], t), pt.e5[1]) if pt.e5 else np.ones(len(s)))
    return out


# ───────────── xwK: собственная доля бумаги ─────────────
def own_days(b, sig):
    """(дни бумаги, накопленное число дней с позицией единичного веса, накопленное число прибыльных из них): сигнал sig по барам, дивиденд — в `b.div`, комиссия — `cel_metr.bar_series`; прибыльный день — доходность
    дня после комиссии больше нуля (как `wr_t`)."""
    sr = M.bar_series(b, np.asarray(sig, float))
    act = np.abs(sr["pos"]) > 0
    return b.days, np.cumsum(act), np.cumsum(act & (sr["g_close"] - sr["cost"] > 0))


def own_share(days, ca, cw, f, min_days=MIN_DAYS):
    """Собственная доля прибыльных дней бумаги по последнюю сессию строго до f; дней в позиции меньше min_days (или нет дней) — None (не исключается)."""
    i = SEL4.before(days, f)
    return None if i < 0 or ca[i] < min_days else float(cw[i]) / float(ca[i])


def pick_excluded(shares, k):
    """Маска bool по 17 бумагам: k бумаг с наименьшей долей среди тех, у кого доля определена (None — не исключается); равенство — порядок списка; определённых меньше k — все они."""
    ok = [j for j, s in enumerate(shares) if s is not None]
    out = np.zeros(len(shares), bool)
    out[sorted(ok, key=lambda j: (shares[j], j))[:k]] = True
    return out


def own_cum(mk, pt, cache=None):
    """{бумага: (дни, накопленные дни с позицией, накопленные прибыльные)} по сигналу основы точки (без отбора и весов); считается один раз на точку и рынок."""
    store = mk.__dict__.setdefault("_xw32", {})
    if pt.name not in store:
        from cel_sel22 import states22
        st = states22(mk, replace(pt, xw=0), cache)
        store[pt.name] = {t: own_days(mk.bars[pt.tf][t], st[t][0]) for t in st}
    return store[pt.name]


def excluded32(mk, pt, f, cache=None):
    """Маска bool по 17 бумагам: исключены из ранга на пересмотре f (`pt.xw` бумаг с наименьшей собственной долей)."""
    cum = own_cum(mk, pt, cache)
    sh = [own_share(*cum[t], f) if t in cum else None for t in D.TICKERS]
    return pick_excluded(sh, pt.xw)


def scores32(mk, pt, f):
    """Счёт ранга `ch126` без исключённых бумаг: места среди оставшихся (`cel_sel20.mean_places`); исключённая — −inf (в ранг не входит)."""
    ex = excluded32(mk, pt, f)
    hh, mom = S24.hh_scores(mk, f, pt.ch), SEL4.mom_scores(mk, f, 63)
    return S20.mean_places(np.where(ex, -np.inf, hh), np.where(ex, -np.inf, mom))


def exclusion_stats(mk, pt, start=D.EVAL_START):
    """Пересмотры периода оценки: {reviews — число, counts — {бумага: сколько раз исключена}, any — доля пересмотров, на которых исключена хотя бы одна}."""
    counts, n, hit = {t: 0 for t in D.TICKERS}, 0, 0
    for f in S16.first_sessions16(mk.cal["D"], "M").values():
        if f < np.datetime64(start.date()):
            continue
        ex = excluded32(mk, pt, f)
        n, hit = n + 1, hit + int(ex.any())
        for j in np.flatnonzero(ex):
            counts[D.TICKERS[j]] += 1
    return {"reviews": n, "counts": counts, "any": hit / n if n else 0.0}


if __name__ == "__main__":
    band = np.array([1, 1, 0, 0, 1, 1, 0, 0], bool)
    cn = np.array([0, 1, 0, 1, 0, 1, 1, 0], bool)
    cm = np.array([0, 0, 1, 0, 0, 0, 0, 1], bool)
    assert list(hm_state(band, cn, cm)) == [False, True, True, False, False, True, False, False]
    assert list(pick_excluded([0.5, None, 0.4, 0.4, 0.6], 2)) == [False, False, True, True, False]
    print("OK")
