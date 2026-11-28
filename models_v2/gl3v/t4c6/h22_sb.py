"""Р5-C6H22: ступень SB — PIT-детектор рыночного структурного сдвига (карточка `C6_CARD_h22.md`, ступень S2; решения — `GATES_H22.md`).

Константы объявлены карточкой до счёта и не подбираются: k = 0,5, порог 5, окно сигнала 66 сессий, ≥ 250 сессий для μ, s, ≥ 12 бумаг в дне, |ψ| ≤ ln 2.
- `mkt_level` — m_t: среднее ln RV^w (среднее 5 последних собственных наблюдений бумаги) по бумагам с RV^w на t; < MIN_TICK бумаг — дня нет;
- `std_u` — u_t = (m_t − μ_{t−1})/s_{t−1}, μ и s — расширяющиеся по сессиям < t (ddof = 1); меньше MIN_SESS сессий — NaN;
- `cusum` — S_t = max(0, S_{t−1} + u_t − k), тревога S_t > H, после тревоги S = 0; `signal` — b_d = 1, если тревога среди последних WIN сессий ≤ d;
- `sb_walk` — ln F = ln F_in + ψ·b_d, ψ = clip(ln mean(y/F_in), ±ln 2) по закрытым парам с b = 1 (< MIN_B строк — ψ = 0); меньше MIN_ROWS строк b = 1 — отказ;
- `shift_b` (SBp) и `perm_b` (к2): сдвиг на SHIFT дат кадра без переноса и перестановка блоков по WIN дат без `np.roll`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4 import c1_fit as F, c1_stage as S
from models_v2.gl3v.t4c5 import h22_core as C

K_CUSUM, H_ALARM, WIN, MIN_SESS, MIN_TICK, RVW = 0.5, 5.0, 66, 250, 12, 5
PSI_MAX, MIN_B, MIN_ROWS, SHIFT, SEED = float(np.log(2.0)), 250, 500, 252, 1


def mkt_level(obs: pd.DataFrame) -> pd.Series:
    """m_t по датам (возрастание). RV^w бумаги — среднее её 5 последних наблюдений (пропуски не заполняются); < RVW наблюдений — нет."""
    o = obs.sort_values(["ticker", "t"], kind="stable")
    rw = o.groupby("ticker")["y"].transform(lambda s: s.rolling(RVW).mean())
    d = pd.DataFrame({"t": o["t"].to_numpy(), "lw": np.log(rw.to_numpy(float))}).dropna()
    g = d.groupby("t")["lw"]
    m, n = g.mean(), g.size()
    return m[n >= MIN_TICK].sort_index()


def std_u(m: np.ndarray, min_s: int = MIN_SESS) -> np.ndarray:
    """u_j = (m_j − μ)/s по сессиям < j (Welford, ddof = 1); меньше min_s предыдущих сессий или s = 0 — NaN."""
    u, n, mu, M2 = np.full(len(m), np.nan), 0, 0.0, 0.0
    for j, x in enumerate(m):
        if n >= min_s and n >= 2 and M2 > 0.0:
            u[j] = (x - mu) / np.sqrt(M2 / (n - 1))
        n += 1
        dx = x - mu
        mu += dx / n
        M2 += dx * (x - mu)
    return u


def cusum(u: np.ndarray, k: float = K_CUSUM, h: float = H_ALARM) -> np.ndarray:
    """Булев массив тревог; u = NaN — обновления нет (S = 0 до начала)."""
    s, out = 0.0, np.zeros(len(u), bool)
    for j, x in enumerate(u):
        if not np.isfinite(x):
            continue
        s = max(0.0, s + x - k)
        if s > h:
            out[j], s = True, 0.0
    return out


def alarms(m: pd.Series) -> pd.Series:
    """Булев ряд тревог по датам-сессиям m."""
    return pd.Series(cusum(std_u(m.to_numpy(float))), index=m.index)


def signal(dates: np.ndarray, al: pd.Series, win: int = WIN) -> np.ndarray:
    """b_d ∈ {0, 1}: тревога среди последних `win` сессий, считая последнюю сессию ≤ d."""
    pos = np.searchsorted(al.index.to_numpy("datetime64[ns]"), dates, side="right")
    cs = np.r_[0, np.cumsum(al.to_numpy(int))]
    return (cs[pos] - cs[np.maximum(pos - win, 0)] > 0).astype(int)


def condition(b: np.ndarray) -> tuple:
    """Р-Г5: (число строк с b = 1, исполнима ли ступень)."""
    n = int(np.sum(b == 1))
    return n, n >= MIN_ROWS


def fit_psi(y: np.ndarray, lf: np.ndarray) -> float:
    """argmin среднего QLIKE по ψ при |ψ| ≤ ln 2: цель выпукла, оптимум — ln mean(y/F), обрезанный границей."""
    return float(np.clip(F.level_l1(y, lf), -PSI_MAX, PSI_MAX))


def sb_walk(fr, steps, lf_in: np.ndarray, b: np.ndarray, require: bool = True):
    """ln F = lf_in + ψ·b. `require` — условие Р-Г5 (контроли на тех же b вызываются с require = False). -> (ln F, журнал с ψ, n_b)."""
    if require and not condition(b)[1]:
        raise ValueError(f"SB не исполняется: строк с b = 1 {condition(b)[0]} < {MIN_ROWS}")
    y = fr["y"].to_numpy(float)

    def fn(tr, te):
        trb = C.closed(fr, tr, te)
        trb = trb[b[trb] == 1]
        psi = 0.0 if len(trb) < MIN_B else fit_psi(y[trb], lf_in[trb])
        return np.where((b[te] == 1) & (psi != 0.0), lf_in[te] + psi, lf_in[te]), {"psi": psi, "n_b": int(len(trb))}
    return S.walk(fr, steps, fn)


def _calendar(fr) -> tuple:
    d = fr["date"].to_numpy("datetime64[ns]")
    u = np.unique(d)
    return d, u, np.searchsorted(u, d)


def shift_b(fr, b: np.ndarray, k: int = SHIFT) -> np.ndarray:
    """SBp: b даты i − k общего календаря кадра (одно значение на дату); первые k дат — 0; без переноса с конца."""
    d, u, pos = _calendar(fr)
    v = pd.Series(b).groupby(d).first().reindex(u).to_numpy(int)
    sh = np.zeros(len(u), int)
    sh[k:] = v[:len(u) - k] if k < len(u) else sh[k:]
    return sh[pos]


def perm_b(fr, b: np.ndarray, block: int = WIN, seed: int = SEED) -> np.ndarray:
    """к2: b по датам календаря кадра переставлен блоками по `block` дат (последний блок — короче), без `np.roll`."""
    d, u, pos = _calendar(fr)
    v = pd.Series(b).groupby(d).first().reindex(u).to_numpy(int)
    ch = [v[i:i + block] for i in range(0, len(v), block)]
    order = np.random.default_rng(seed).permutation(len(ch))
    return np.concatenate([ch[k] for k in order])[pos]
