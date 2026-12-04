"""K6: движок комбинаций. Позиция комбинации (стратегия, бумага, сигнал, риск, исполнительный слой) на ВСЁМ ряду бумаги.

Те же функции `v4_c22a`, что в `approach_a_v4` (strategies_walkforward_v4.py:471-638): `dispatch_signals`, `dispatch_strength`,
`dispatch_bt_atr_v3` (с `WARMUP`, `log_trades=0`), `execution_layer`. Автомат запускается ОДИН раз с бара WARMUP=200 до конца
ряда и режется по году (в коде: `dispatch_bt_atr_v3(..., WARMUP, test_end, 1)` и `pos[ys:ye]`, не с начала года). Для S1/S2 (Contrarian)
автомат причинный: позиция до бара end_idx не зависит от end_idx (проверяется тестом), значит срез полного ряда = позиция кода.
Индекс комбинации плоский: k = (i_sig * n_rm + i_rm) * n_ep + i_ep; порядок сеток — `expand_grid` (sorted ключи, product).
"""
import numpy as np
import pandas as pd

from .. import a_varianty, pozicii_a

STRATEGII = ("S1", "S2")


def seti(sid):
    """(sig_grid, rm_grid, exec_grid) — ровно как в approach_a_v4 для Contrarian/daily."""
    swf, v4 = pozicii_a.zagruzit_kod()
    return (swf.expand_grid(swf.SIGNAL_GRIDS[sid]), swf.expand_grid(v4.RM_GRIDS_V4[("Contrarian", "daily")]),
            swf.expand_grid(v4.EXEC_GRID_DAILY))


def razmery():
    return {s: [len(x) for x in seti(s)] for s in STRATEGII}


def massivy(ticker, ceny):
    return a_varianty._massivy(ticker, ceny)


def _sig(sid, a, sp):
    _, v4 = pozicii_a.zagruzit_kod()
    sig, ex = v4.dispatch_signals(sid, a["close"], a["high"], a["low"], a["volume"], a["ind"], a["sma"],
                                  {}, {}, {}, {}, None, sp)
    st = v4.dispatch_strength(sid, a["close"], a["ind"], a["sma"], {}, {}, {}, {}, sp)
    return sig, ex, st


def _raw(sid, a, sig, ex, rm):
    _, v4 = pozicii_a.zagruzit_kod()
    return v4.dispatch_bt_atr_v3(sid, sig, ex, a["close"], a["high"], a["low"], a["ind"], rm, v4.WARMUP, len(a["close"]), 0)[0]


def _sloj(raw, st, ep):
    _, v4 = pozicii_a.zagruzit_kod()
    return v4.execution_layer(raw, st, ep["consec_entry"], ep["min_hold"], ep["cooldown_bars"], ep["min_strength"])


def polnaya_setka(sid, a):
    """Позиции всех комбинаций: int8 (K, n), K = n_sig·n_rm·n_ep."""
    sg, rg, eg = seti(sid)
    n = len(a["close"])
    out = np.zeros((len(sg) * len(rg) * len(eg), n), np.int8)
    k = 0
    for sp in sg:
        sig, ex, st = _sig(sid, a, sp)
        for rm in rg:
            raw = _raw(sid, a, sig, ex, rm)
            for ep in eg:
                out[k] = _sloj(raw, st, ep)
                k += 1
    return out


def pozicija_odnoj(sid, a, sp, rm, ep):
    """Позиция одной комбинации на всём ряду (float64, значения {−1,0,1})."""
    sig, ex, st = _sig(sid, a, sp)
    return _sloj(_raw(sid, a, sig, ex, rm), st, ep)


def golos(stack):
    """Голосование топ-K (строки 628-631 кода): sign(Σ) при среднем |pos| > 0,5."""
    stack = np.asarray(stack, float)
    mag = np.mean(np.abs(stack), axis=0)
    return np.where(mag > 0.5, 1.0, 0.0) * np.sign(np.sum(stack, axis=0))


def indeks(sid, sp, rm, ep):
    """Плоский индекс комбинации по значениям (после json-кругового прохода значения равны сеточным)."""
    sg, rg, eg = seti(sid)
    return (sg.index(sp) * len(rg) + rg.index(rm)) * len(eg) + eg.index(ep)


def razlozhit(sid, k):
    sg, rg, eg = seti(sid)
    i, ie = divmod(int(k), len(eg))
    return i // len(rg), i % len(rg), ie


def granicy_godov(dates, goda):
    """[(a, b)] строк года; для первого года a = max(начало года, WARMUP)."""
    swf, v4 = pozicii_a.zagruzit_kod()
    out = []
    for g in goda:
        a, b = swf._year_bounds(pd.DatetimeIndex(dates), g)
        out.append((max(a, v4.WARMUP), b))
    return out
