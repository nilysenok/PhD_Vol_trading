"""Т-009, Л47: правила круга 18 (CEL_KARTOCHKA.md, «Круг 18 — сетка разработки», объявлена 08.12.2026 до счёта) — ансамбли по длине канала S3 (`eg`, `ea`) и по сигналам S4 (`ug`), удержание до собственного выхода
(`ks`), одна и две бумаги (`top1`, `top2`). Остальное — прежние правила: полоса B4x, канал Дончиана H1, `xd`, фильтр `mf100e50` (`cel_sel12`, `cel_sel14`, `cel_sel15`, `cel_sel16`), три места по рангу `dm63a63`.
Только прошлое: ранг и условие абсолютного моментума — по данным ДО первой сессии периода, индекс — прошлая сессия; канал участника — по закрытым барам (окно N предыдущих баров, `cel_strat.prev_max`); состояние
s[t] — позиция после закрытия бара t. Плеча нет: сумма весов (позиции / 17) на любом баре не больше 1 — проверка-утверждение (`cel_sel12.check_leverage`) в самом счёте позиций.

eg / ea (S3, MA). Участники — каналы Дончиана H1 длин N (M = N у каждого), каждый со своим состоянием (с `xd` — выход каждого только на последнем баре сессии). Доля бумаги на баре: `eg` — доля участников в длинном
  состоянии (0; 1/3; 2/3; 1 при трёх); `ea` — 1, если длинный хоть один участник, иначе 0. Бумага «с сигналом» (получает место при отборе) — если длинный хоть один участник. Позиция = 17 × вес места × доля.
ug (S4, MB). Участники — полоса H4 (p40, m3) и каналы H1 длин N; каждый — со своим состоянием (с `xd` — выход каждого на последнем баре сессии) и со своим неполным входом `mf100e50`: если на баре входа
  участника индекс ниже средней, его вклад до его следующего входа × 0,5 (`cel_sel12.entry_mult` на состоянии участника). Доля бумаги = среднее вкладов участников; бумага «с сигналом» — если длинный хоть один.
ks (MC). Места (три) занимают бумаги, у которых длинное состояние: бумага, уже державшая место, остаётся на нём до СВОЕГО выхода (состояние не длинное) — выпадение из отбора при пересмотре её не закрывает; новая
  бумага (в первых N по рангу, с выполненным условием абсолютного моментума и сигналом) получает место, только когда оно свободно; больше N бумаг одновременно не бывает.
top n (MD). Число мест n (1 или 2); вес места — 1/n, но не больше 50 % капитала: одна бумага — 50 % (остальное в деньгах), две — по 50 %."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel13 as S13  # noqa: E402
import cel_sel14 as S14  # noqa: E402
import cel_sel15 as S15  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_strat as S  # noqa: E402

njit = S.njit
CAP = 0.5                                                          # потолок веса одной бумаги (доля капитала)


def place_weight(n):
    """Позиция («среднее по 17» = 17 × вес) бумаги на одном из n мест: 1/n, не больше 50 % капитала (одна бумага — 50 %)."""
    return min(M.NT / n, CAP * M.NT)


def scale18(pt):
    """Масштаб Wide (просадка единичной позиции): позиция бумаги с полным весом места."""
    return place_weight(pt.o("top"))


# ───────────── ансамбли ─────────────
def ens_share(parts, mode):
    """Доля бумаги по участникам ансамбля S3: parts — состояния участников по барам; `g` — доля длинных (среднее), `a` — 1, если длинный хоть один."""
    a = np.array([np.asarray(p) > 0 for p in parts], float)
    return a.mean(axis=0) if mode == "g" else a.max(axis=0)


def ens_parts(mk, pt, cache=None):
    """{бумага: [состояния участников S3 по барам]}: канал N (M = N) каждого участника — `cel_sel13.s3_channel` на точке с этим N; с `xd` — выход каждого на последнем баре сессии."""
    chans = [S13.s3_channel(mk, replace(pt, a=n), cache) for n in pt.ens]
    out = {}
    for t in chans[0]:
        parts = [np.asarray(c[t]) > 0 for c in chans]
        out[t] = [S15.xe_state(mk.bars[pt.tf][t], s, pt.xe) > 0 for s in parts] if pt.xe else parts
    return out


def ens_states(mk, pt, cache=None):
    """{бумага: (сигнал bool по барам — длинный хоть один участник, доля бумаги по барам)} ансамбля S3."""
    out = {}
    for t, parts in ens_parts(mk, pt, cache).items():
        share = ens_share(parts, pt.ew)
        out[t] = (share > 0, share)
    return out


def donchian_n(mk, pt, t, b, n, cache=None):
    """Состояние канала H1 длины n (M = n) бумаги t на барах b точки (`cel_sel14.donchian_on`); при кэше — один счёт на (таймфрейм, бумага, n)."""
    key = ("dn18", pt.tf, t, n)
    if cache is None or key not in cache:
        v = S14.donchian_on(mk, replace(pt, dn=n), t, b).astype(float)
        if cache is not None:
            cache[key] = v
        return v
    return cache[key]


def ug_parts(band, chans):
    """Участники S4: полоса и каналы."""
    return [np.asarray(band, float), *chans]


def ug_share(contrib):
    """Доля бумаги S4 = среднее вкладов участников (вклад = состояние × множитель неполного входа участника)."""
    return np.mean(contrib, axis=0)


def ug_states(mk, pt, cache=None):
    """{бумага: (сигнал bool — длинный хоть один участник, доля бумаги)} точки S4 с градацией `ug`: каждый участник — со своим `xd` и своим неполным входом `pt.e5` (флаг индекса на баре входа участника)."""
    out = {}
    for t, s0 in R4.states(mk, pt, cache).items():
        b = mk.bars[pt.tf][t]
        parts = ug_parts(s0, [donchian_n(mk, pt, t, b, n, cache) for n in pt.ug])
        if pt.xe:
            parts = [S15.xe_state(b, s, pt.xe) for s in parts]
        fl = S12.flag_of(mk, pt, pt.e5[0], t)
        out[t] = (np.any([s > 0 for s in parts], axis=0), ug_share([(s > 0) * S12.entry_mult(s, fl, pt.e5[1]) for s in parts]))
    return out


def s3_states(mk, pt, cache=None):
    """{бумага: (сигнал bool, множитель)} точки S3 без ансамбля: канал `cel_sel13` под `xd` (как `cel_sel16.positions_s3`)."""
    out = {}
    for t, (s, m) in S13.bar_states13(mk, pt, cache).items():
        out[t] = (S15.xe_state(mk.bars[pt.tf][t], s, pt.xe) > 0 if pt.xe else s, m)
    return out


def states18(mk, pt, cache=None):
    """{бумага: (сигнал bool по барам, доля / множитель по барам)} точки круга 18: ансамбль S3 (`ens`), градация S4 (`ug`), иначе состояния точки (S3 — `s3_states`, S4 — `cel_sel16.bar_states16`)."""
    if pt.ens:
        return ens_states(mk, pt, cache)
    if pt.ug:
        return ug_states(mk, pt, cache)
    return s3_states(mk, pt, cache) if pt.strat == "S3" else S16.bar_states16(mk, pt, cache)


# ───────────── места: удержание до своего выхода ─────────────
@njit(cache=True)
def _alloc_ks(sig, ent, mi, order, places, pool):
    g_n, n = sig.shape
    out = np.zeros((g_n, n), dtype=np.bool_)
    hold = np.zeros(n, dtype=np.bool_)
    for g in range(g_n):
        m, cnt = mi[g], 0
        for j in range(n):
            if hold[j] and sig[g, j]:
                cnt += 1
            else:
                hold[j] = False
        for r in range(pool):
            if cnt >= places or order[m, r] < 0:
                break
            j = order[m, r]
            if ent[g, j] and not hold[j]:
                hold[j] = True
                cnt += 1
        out[g] = hold
    return out


def alloc_ks(sig, ent, mi, order, places, pool):
    """Кто занимает места на каждом ключе сетки (bool [ключи × 17]) при удержании `ks`: бумага остаётся, пока есть её сигнал sig; новая — из первых pool по рангу при сигнале и допуске (ent), если место свободно."""
    return _alloc_ks(sig, ent, mi, order, places, pool)


# ───────────── позиции ─────────────
def held_grid(mk, pt, cache=None):
    """(бумаги, ключи баров бумаг, общая сетка ключей, held [ключи × 17] — кто занимает места, множитель [ключи × 17] — доля / множитель бумаги): места по рангу (`cel_sel16.month_ranks16`; три места либо
    `o('top')`); при `ks` — удержание до собственного выхода."""
    n, bs = pt.o("top"), states18(mk, pt, cache)
    tk = [t for t in D.TICKERS if t in bs]
    keys = {t: S12.bar_keys(mk.bars[pt.tf][t]) for t in tk}
    grid = np.unique(np.concatenate([keys[t] for t in tk]))
    sig, mul = np.zeros((len(grid), M.NT), bool), np.ones((len(grid), M.NT))
    for t in tk:
        j = D.TICKERS.index(t)
        sig[:, j], mul[:, j] = S12.on_grid(grid, keys[t], bs[t][0], False), S12.on_grid(grid, keys[t], bs[t][1], 1.0)
    order, mi, ok, _ = S16.month_ranks16(mk, pt, grid)
    held = alloc_ks(sig, sig & ok[mi], mi, order, n, n) if pt.ks else S12._alloc(sig & ok[mi], mi, order, n, n, False)
    return tk, keys, grid, held, mul


def positions18(mk, pt, cache=None):
    """Позиции бумаг точки P18 на общей сетке баров: места (`held_grid`), вес места — `place_weight`, множитель — доля бумаги (`states18`); сумма весов ≤ 1 проверяется."""
    tk, keys, grid, held, mul = held_grid(mk, pt, cache)
    p = place_weight(pt.o("top")) * held * mul
    S12.check_leverage(p)
    return {t: p[np.searchsorted(grid, keys[t]), D.TICKERS.index(t)] for t in tk}


def max_held(mk, pt, cache=None):
    """Наибольшее число бумаг, занимающих места одновременно, на любом баре общей сетки (при `ks` не больше числа мест)."""
    held = held_grid(mk, pt, cache)[3]
    return int(held.sum(axis=1).max()) if len(held) else 0


if __name__ == "__main__":
    assert place_weight(1) == place_weight(2) == 8.5 and place_weight(3) == M.NT / 3
    assert list(ens_share([[1, 1, 0], [0, 1, 0], [0, 1, 1]], "g")) == [1 / 3, 1.0, 1 / 3] and list(ens_share([[1, 1, 0], [0, 1, 0], [0, 1, 1]], "a")) == [1, 1, 1]
    print("OK")
