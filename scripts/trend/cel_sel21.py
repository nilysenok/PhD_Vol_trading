"""Т-009, Л52: правила круга 21 (CEL_KARTOCHKA.md, «Круг 21 — сетка разработки», объявлена 08.12.2026 до счёта) — сила бумаги относительно индекса `rsN` (Г37), ширина рынка `bfNe50` (Г38), режим ключевой ставки
`krWe50` (Г39), ранг со знаком `esW` (Г36). Остальное — прежнее: состояния S4u / S3x (`cel_sel19.states19`), три места по рангу, условие абсолютного моментума `a63`, пересмотр в первую сессию месяца.
Только прошлое: все флаги — по последней завершённой сессии (для баров внутри дня — строго раньше дня бара, `cel_dannye.asof_flag`), ранг — по закрытиям строго до первой сессии месяца. Плеча нет: сумма весов
(позиции / 17) на любом баре не больше 1 — проверка-утверждение в счёте позиций (`cel_sel12.check_leverage`).

rsN. Отношение = закрытие бумаги / закрытие IMOEX на дату её сессии (последнее не позже даты). Условие на сессии k: отношение[k] > простая средняя отношения за N сессий бумаги по k включительно; история короче N
  сессий или нет индекса — условие не выполнено. Флаг сессии k действует на бары со следующей сессии. Условие входит в состояние бумаги (state × флаг): при невыполнении место в деньгах (вес 0), позиция возвращается,
  когда условие выполнено и состояние основы длинное; возврат — новый вход для множителя неполного входа основы (`mf100e50`), поскольку условие — часть состояния. Применяется после `xd`.
bfNe50. Ширина на сессии k: доля бумаг набора с закрытием выше собственной простой средней за N сессий (по k включительно) среди бумаг с историей не короче N сессий (бумага без истории в знаменатель не входит;
  нет ни одной — ширина не определена, ограничение включено). Ширина < 0,5 — новые входы с весом × 0,5, удержание без изменений (`cel_sel12.entry_mult`, как `mfNe50`). У S4u заменяет `mf100e50`, у S3x — добавляется.
krWe50. Ряд ставки — тот же, что в штатном счёте Шарпа (`mk.rate`, `cel_dannye.read_rate`): ставка на каждую сессию календаря рынка, приращение сессии k = ставка[k] − ставка[k−1]. Ставка повышалась «за последние W
  сессий», если наибольшее из W приращений сессий k−W+1 … k больше нуля. Тогда новые входы с весом × 0,5, удержание без изменений; множитель входа — произведение с множителем основы (`mf100e50` у S4u).
esW. (C[i] − C[i−W]) / Σ|C[k] − C[k−1]| по k = i−W+1 … i (цена закрытия, со знаком), i — последняя сессия строго раньше пересмотра; i < W или нулевой путь — бумага в ранг не входит. Равные значения —
  порядок списка бумаг (`cel_sel16.ranking`, устойчивая сортировка)."""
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
import cel_sel12 as S12  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel18 as S18  # noqa: E402
import cel_sel19 as S19  # noqa: E402
import cel_sel20 as S20  # noqa: E402

PART = 0.5                                                         # вес нового входа при включённом ограничении (bf, kr)
HALF = 0.5                                                         # порог ширины рынка


# ───────────── ранг esW ─────────────
def es_of(c, i, w):
    """Прямолинейность со знаком: (c[i] − c[i−w]) / Σ|дневных изменений| за w сессий; нет истории или нулевой путь — −inf."""
    if i < w:
        return -np.inf
    path = float(np.abs(np.diff(c[i - w:i + 1])).sum())
    return float(c[i] - c[i - w]) / path if path > 0 else -np.inf


def score_vector21(mk, f, code):
    """Счёт ранга `code` (esW — здесь; остальные — `cel_sel20.score_vector`) по 17 бумагам на пересмотре f."""
    if code[:2] == "es":
        return S20.per_ticker(mk, f, int(code[2:]), es_of)
    return S20.score_vector(mk, f, code)


# ───────────── флаги (+1 — полный вес / условие выполнено) ─────────────
def bar_flag(dates, flags, b, tf):
    """Флаг на бары b: последняя сессия ряда dates не позже дня бара (дневные бары) либо строго раньше (внутридневные)."""
    return D.asof_flag(dates, flags, b.day, tf != "D")


def ratio_of(mk, t):
    """(даты сессий бумаги t, отношение закрытия бумаги к закрытию IMOEX на дату сессии; нет индекса — NaN)."""
    dates, close = mk.ref["own"][t]
    with np.errstate(invalid="ignore", divide="ignore"):
        return dates, np.asarray(close, float) / S19.index_on(mk, dates)


def rs_flags(mk, t, n):
    """(даты сессий бумаги t, флаги `cel_dannye.day_flags`): +1 — отношение к IMOEX выше простой средней за n сессий по эту включительно, −1 — ниже, 0 — равно, история короче n или нет индекса; условие выполнено при +1."""
    dates, ratio = ratio_of(mk, t)
    return dates, D.day_flags(dates, ratio, n)


def share_of(up, have):
    """Доля бумаг выше средней среди бумаг с историей (NaN — нет ни одной)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(have > 0, up / np.maximum(have, 1), np.nan)


def breadth_days(mk, n):
    """(календарь сессий рынка, флаг ширины +1 / −1): +1 — доля бумаг набора выше своей средней за n сессий не меньше 0,5."""
    cal = mk.cal["D"]
    up, have = np.zeros(len(cal)), np.zeros(len(cal))
    for dates, close in mk.ref["own"].values():
        fl = D.day_flags(dates, close, n)
        known = (np.arange(len(dates)) >= n - 1).astype(np.int8)                 # история не короче n сессий
        up += D.asof_flag(dates, (fl > 0).astype(np.int8), cal, False)
        have += D.asof_flag(dates, known, cal, False)
    with np.errstate(invalid="ignore"):
        return cal, np.where(share_of(up, have) >= HALF, 1, -1).astype(np.int8)


def rate_steps(r):
    """Приращения ставки между соседними сессиями (первая сессия — 0)."""
    return np.r_[0.0, np.diff(r)]


def kr_days(mk, w):
    """(календарь сессий рынка, флаг ставки +1 / −1): −1 — наибольшее из w последних приращений ставки больше нуля."""
    cal, rate = mk.cal["D"], mk.rate
    rd, rv = rate.index.values.astype("datetime64[D]"), rate.values.astype(float)
    i = np.searchsorted(rd, cal, side="right") - 1
    r = np.where(i >= 0, rv[np.maximum(i, 0)], np.nan)
    with np.errstate(invalid="ignore"):
        inc = (rate_steps(r) > 0).astype(float)
    up = pd.Series(inc).rolling(w, min_periods=1).max().values > 0
    return cal, np.where(up, -1, 1).astype(np.int8)


def soft_flags(mk, pt, t, b):
    """[(флаг на барах, вес)] неполных входов точки: `e5` основы (индекс ниже SMA), `bf` (ширина), `kr` (ставка)."""
    out = []
    if pt.e5:
        out.append((S12.flag_of(mk, pt, pt.e5[0], t), pt.e5[1]))
    if pt.bf:
        out.append((bar_flag(*breadth_days(mk, pt.bf), b, pt.tf), PART))
    if pt.kr:
        out.append((bar_flag(*kr_days(mk, pt.kr), b, pt.tf), PART))
    return out


# ───────────── состояния ─────────────
def states21(mk, pt, cache=None):
    """{бумага: (сигнал bool по барам, множитель по барам)} точки круга 21: состояния основы без неполного входа (`cel_sel19.states19`), условие `rs` (state × флаг), затем множители неполных входов по состоянию
    после условия; точка без правил состояния (QD) — как `cel_sel19.states19`."""
    if not (pt.rs or pt.bf or pt.kr):
        return S19.states19(mk, pt, cache)
    out = {}
    for t, (s0, _) in S19.states19(mk, replace(pt, e5=(), rs=0, bf=0, kr=0), cache).items():
        b, s = mk.bars[pt.tf][t], np.asarray(s0, float)
        if pt.rs:
            s = s * (bar_flag(*rs_flags(mk, t, pt.rs), b, pt.tf) > 0)
        m = np.ones(len(s))
        for fl, part in soft_flags(mk, pt, t, b):
            m = m * S12.entry_mult(s, fl, part)
        out[t] = (s > 0, m)
    return out


# ───────────── отбор ─────────────
def review21(mk, pt):
    """Отбор по месяцам пересмотра для ранга `pt.rn` (esW): (ключи, первые сессии, порядок бумаг [месяцев × 17] (−1 — нет), ok — условие абсолютного моментума на пересмотре)."""
    flags = SEL4.abs_flags(mk, pt.la)
    keys, firsts, rows, oks = [], [], [], []
    for key, f in S16.first_sessions16(mk.cal["D"], "M").items():
        row = np.full(M.NT, -1, dtype=np.int64)
        o = S16.ranking(score_vector21(mk, f, pt.rn))
        row[:len(o)] = o
        keys.append(key), firsts.append(f), rows.append(row), oks.append(SEL4.abs_pass(mk, f, flags))
    shape = (len(keys), M.NT)
    return np.array(keys, dtype=np.int64), np.array(firsts, dtype="datetime64[D]"), np.array(rows, dtype=np.int64).reshape(shape), np.array(oks, dtype=bool).reshape(shape)


def month_ranks21(mk, pt, grid):
    """(порядок [месяцев × 17], индекс месяца по ключам сетки, ok, веса — нули) для `cel_sel12._alloc`; без `rn` — ранг основы (`cel_sel16.month_ranks16`)."""
    if not pt.rn:
        return S16.month_ranks16(mk, pt, grid)
    keys, _, order, ok = review21(mk, pt)
    days = (grid // 64).astype("datetime64[D]")
    mon, inv = np.unique(S16.period_key16(days, "M"), return_inverse=True)
    idx = {int(k): i for i, k in enumerate(keys)}
    o, okk = np.full((len(mon), M.NT), -1, dtype=np.int64), np.ones((len(mon), M.NT), bool)
    for i, k in enumerate(mon):
        if int(k) in idx:
            o[i], okk[i] = order[idx[int(k)]], ok[idx[int(k)]]
    return o, inv.astype(np.int64), okk, np.zeros((len(mon), M.NT))


def selection_runs21(mk, pt, start=D.EVAL_START):
    """Заходы бумаг в отбор за период оценки: {runs, ses, per} (как `cel_sel19.selection_runs19`; ранг `esW` — здесь)."""
    if not pt.rn:
        return S19.selection_runs19(mk, pt, start)
    keys, firsts, order, ok = review21(mk, pt)
    sel, cal = S16.selection_matrix(order, ok, pt.o("top")), mk.cal["D"]
    ends = np.r_[np.searchsorted(cal, firsts[1:], side="left"), len(cal)] if len(firsts) else np.array([], int)
    ses = ends - np.searchsorted(cal, firsts, side="left") if len(firsts) else np.array([], int)
    use = firsts >= np.datetime64(start.date()) if len(firsts) else np.array([], bool)
    runs = tot_ses = tot_per = 0
    for j in range(M.NT):
        on = sel[:, j] & use
        runs += int((on & ~np.r_[False, on[:-1]]).sum())
        tot_ses += int(ses[on].sum())
        tot_per += int(on.sum())
    return {"runs": runs, "ses": tot_ses / runs if runs else 0.0, "per": tot_per / runs if runs else 0.0}


# ───────────── места и позиции ─────────────
def held_grid21(mk, pt, cache=None):
    """(бумаги, ключи баров бумаг, общая сетка ключей, held [ключи × 17] — кто занимает места, множитель [ключи × 17]): три места по рангу `month_ranks21`, состояния — `states21`."""
    n, bs = pt.o("top"), states21(mk, pt, cache)
    tk = [t for t in D.TICKERS if t in bs]
    keys = {t: S12.bar_keys(mk.bars[pt.tf][t]) for t in tk}
    grid = np.unique(np.concatenate([keys[t] for t in tk]))
    sig, mul = np.zeros((len(grid), M.NT), bool), np.ones((len(grid), M.NT))
    for t in tk:
        j = D.TICKERS.index(t)
        sig[:, j], mul[:, j] = S12.on_grid(grid, keys[t], bs[t][0], False), S12.on_grid(grid, keys[t], bs[t][1], 1.0)
    order, mi, ok, _ = month_ranks21(mk, pt, grid)
    return tk, keys, grid, S12._alloc(sig & ok[mi], mi, order, n, n, False), mul


def positions21(mk, pt, cache=None):
    """Позиции бумаг точки P21 на общей сетке баров: вес места `cel_sel18.place_weight` × место × множитель; сумма весов ≤ 1 проверяется."""
    tk, keys, grid, held, mul = held_grid21(mk, pt, cache)
    p = S18.place_weight(pt.o("top")) * held * mul
    S12.check_leverage(p)
    return {t: p[np.searchsorted(grid, keys[t]), D.TICKERS.index(t)] for t in tk}


def max_held21(mk, pt, cache=None):
    """Наибольшее число бумаг, занимающих места одновременно, на любом баре общей сетки."""
    held = held_grid21(mk, pt, cache)[3]
    return int(held.sum(axis=1).max()) if len(held) else 0


def limit_share(mk, pt, start=D.EVAL_START):
    """Доля сессий календаря рынка с start, на которых ограничение точки включено (`bf`: ширина < 0,5; `kr`: ставка повышалась за W сессий); точка без такого правила — None."""
    if not (pt.bf or pt.kr):
        return None
    cal, fl = breadth_days(mk, pt.bf) if pt.bf else kr_days(mk, pt.kr)
    use = cal >= np.datetime64(start.date())
    return float((fl[use] < 0).mean()) if use.any() else 0.0


if __name__ == "__main__":
    c = np.array([1.0, 2, 3, 2, 2, 5])
    assert es_of(c, 5, 5) == 4 / 6 and es_of(-c, 5, 5) == -4 / 6 and np.isinf(es_of(c, 3, 5))
    print("OK")
