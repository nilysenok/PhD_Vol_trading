"""Т-008, Л38: правила круга 12 (CEL_KARTOCHKA.md, «Круг 12 — сетка разработки») — замещение `zrM`/`zsM`, веса по бумагам с сигналом `wS`/`wS50`, мягкий фильтр `mfLsF`, неполный вход `mfLe50`.
Плеча нет: на любом баре сумма весов (в «среднем по 17» — сумма позиций / 17) не больше 1 — проверка-утверждение `check_leverage` в самом счёте позиций. Только прошлое: ранг — по данным ДО первой сессии
месяца (как отбор `lm63`), индекс — закрытие последней завершённой сессии (прежний `mkt`); состояние s[t] — позиция после закрытия бара t.

Общая сетка баров. Бары бумаг не имеют общих меток времени: ключ бара — (день, номер бара в дне). Сигнал бумаги на ключе — её последнее состояние не позже ключа; позиция бара бумаги — решение на его ключе.
alloc. Места: n = число мест (3). Пул — первые M по рангу (ранг — моментум 63 сессии, пересмотр в первую сессию месяца), у которых есть сигнал (длинное состояние с учётом фильтра `h`/`e`).
  `zr` — на каждом баре места получают первые n бумаг пула по рангу (бумага рангом ниже уступает место, когда сигнал появился у бумаги рангом выше). `zs` — бумага держит место до собственного выхода
  (потери сигнала) или до выхода из первых M при пересмотре; свободные места заполняются первыми по рангу из пула. Без замещения — M = n (первые n по рангу; бумага вне них места не берёт).
weights. `Nu` — 1/n на место (свободное место — в деньгах); `S` — 1/k по k бумагам, занимающим места (сумма 1, пока есть хоть одна); `S50` — то же с потолком 0,5 на бумагу.
soft. Множитель мягкого фильтра: индекс последней завершённой сессии ниже средней L — вес каждой позиции × F (позиция не закрывается), выше — × 1. e5. Вход при индексе ниже средней принимается с весом × долю;
  множитель закрепляется на входе и до следующего входа не доращивается."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel11 as S11  # noqa: E402
import cel_strat as S  # noqa: E402

njit = S.njit
TOL = 1e-9


# ───────────── множители фильтра ─────────────
def soft_mult(flag, f):
    """Мягкий фильтр: флаг > 0 (индекс выше средней) — вес 1, иначе — f; позиция не закрывается."""
    return np.where(np.asarray(flag) > 0, 1.0, float(f))


def entry_mult(s, flag, part):
    """Неполный вход: множитель бара = 1, если на баре входа индекс выше средней, иначе part; держится до следующего входа (без доращивания)."""
    up = np.asarray(flag) > 0
    ent = (s > 0) & (np.r_[0.0, s[:-1]] <= 0)
    return np.r_[1.0, np.where(up[ent], 1.0, float(part))][np.cumsum(ent)]


def flag_of(mk, pt, length, t):
    """Прежний флаг `mkt` (IMOEX последней завершённой сессии выше SMA length) на барах бумаги t."""
    return R2.filter_flag(mk, SimpleNamespace(filt="mkt", sma=length, tf=pt.tf), t, mk.bars[pt.tf][t])


def bar_states(mk, pt, cache=None):
    """{бумага: (сигнал bool по барам, множитель по барам)}: база точки (`cel_run4.states`), фильтр `h`/`e` (`cel_sel11.mf_states`) либо мягкий / неполный вход."""
    st = R4.states(mk, pt, cache)
    if pt.mf:
        st = S11.mf_states(mk, pt, st)
    out = {}
    for t, s in st.items():
        m = np.ones(len(s))
        if pt.sf:
            m = soft_mult(flag_of(mk, pt, pt.sf[0], t), pt.sf[1])
        elif pt.e5:
            m = entry_mult(s, flag_of(mk, pt, pt.e5[0], t), pt.e5[1])
        out[t] = (np.asarray(s) > 0, m)
    return out


# ───────────── общая сетка баров ─────────────
def bar_keys(b):
    """Ключ бара: день × 64 + номер бара в дне."""
    k = np.arange(len(b.c)) - np.searchsorted(b.day, b.day, side="left")
    return b.day.astype("datetime64[D]").astype(np.int64) * 64 + k


def on_grid(grid, keys, x, fill):
    """Значения x бумаги (по её ключам) на общей сетке: последнее известное значение не позже ключа сетки, до первого бара — fill."""
    ix = np.searchsorted(keys, grid, side="right") - 1
    return np.where(ix >= 0, np.asarray(x)[np.maximum(ix, 0)], fill)


def month_ranks(mk, pt, grid):
    """(order [месяцев × 17]: номер бумаги по рангу, −1 — нет; индекс месяца по ключам сетки). Ранг — моментум `pt.lm` сессий по данным до первой сессии месяца (как отбор `cel_sel4`)."""
    days = (grid // 64).astype("datetime64[D]")
    mon, inv = np.unique(SEL4.period_key(days, pt.per), return_inverse=True)
    first = SEL4.first_sessions(mk.cal["D"], pt.per)
    order = np.full((len(mon), M.NT), -1, dtype=np.int64)
    for i, key in enumerate(mon):
        if key in first:
            sc = SEL4.mom_scores(mk, first[key], pt.lm)
            o = np.argsort(-sc, kind="stable")
            o = o[np.isfinite(sc[o])]
            order[i, :len(o)] = o
    return order, inv.astype(np.int64)


@njit(cache=True)
def _alloc(sig, mi, order, places, pool, sticky):
    """Кто занимает места на каждом ключе сетки (bool [ключи × 17])."""
    g_n, n = sig.shape
    rank = np.full((order.shape[0], n), 1000000, dtype=np.int64)
    for m in range(order.shape[0]):
        for r in range(n):
            if order[m, r] >= 0:
                rank[m, order[m, r]] = r
    out = np.zeros((g_n, n), dtype=np.bool_)
    hold = np.zeros(n, dtype=np.bool_)
    for g in range(g_n):
        m, cnt = mi[g], 0
        for j in range(n):
            if sticky and hold[j] and sig[g, j] and rank[m, j] < pool:
                cnt += 1
            else:
                hold[j] = False
        for r in range(pool):
            if cnt >= places or order[m, r] < 0:
                break
            j = order[m, r]
            if sig[g, j] and not hold[j]:
                hold[j] = True
                cnt += 1
        out[g] = hold
    return out


def hold_weight(k, wm, places):
    """Позиция («среднее по 17» = 17 × вес) одной бумаги при k занятых местах: вес Nu — 1/places; S — 1/k; S50 — 1/k, но не больше 0,5. Форма 17 / n — как у отбора `cel_run2.weight_k` (побитно)."""
    k = np.maximum(np.asarray(k), 1)
    if wm == "Nu":
        return np.full(len(k), M.NT / places)
    w = M.NT / k
    return np.minimum(w, 0.5 * M.NT) if wm == "S50" else w


def check_leverage(p):
    """Плеча нет: сумма весов на любом баре (сумма позиций / 17) не больше 1."""
    tot = np.abs(p).sum(axis=1) / M.NT
    if len(tot) and tot.max() > 1.0 + TOL:
        raise AssertionError(f"плечо: сумма весов {tot.max():.6f} > 1")


def positions12(mk, pt, cache=None):
    """Позиции бумаг точки P12 по её барам: вес места × множитель фильтра × 17 («среднее по 17»); сумма весов ≤ 1 проверяется."""
    n, bs = pt.o("top"), bar_states(mk, pt, cache)
    tk = [t for t in D.TICKERS if t in bs]
    keys = {t: bar_keys(mk.bars[pt.tf][t]) for t in tk}
    grid = np.unique(np.concatenate([keys[t] for t in tk]))
    sig, mul = np.zeros((len(grid), M.NT), bool), np.ones((len(grid), M.NT))
    for t in tk:
        j = D.TICKERS.index(t)
        sig[:, j], mul[:, j] = on_grid(grid, keys[t], bs[t][0], False), on_grid(grid, keys[t], bs[t][1], 1.0)
    order, mi = month_ranks(mk, pt, grid)
    pool, sticky = (pt.rep[1], pt.rep[0] == "zs") if pt.rep else (n, False)
    held = _alloc(sig, mi, order, n, pool, sticky)
    p = hold_weight(held.sum(axis=1), pt.wm, n)[:, None] * held * mul
    check_leverage(p)
    return {t: p[np.searchsorted(grid, keys[t]), D.TICKERS.index(t)] for t in tk}


def scale_of(pt):
    """Масштаб Wide (просадка единичной позиции): 17 / число мест (как у отбора с равными весами и у `wiv`)."""
    return M.NT / pt.o("top")
