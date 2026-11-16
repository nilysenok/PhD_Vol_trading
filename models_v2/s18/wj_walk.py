"""W2-J (Ж-275 п. 4, Ж-276 пп. 1, 5–7; карточка `docs/otchety/harj_struct/W2/J/CARD.md`): обучаемое правило частичного обновления параметров C-K по ошибкам прошлых обновлений.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории; не независимое подтверждение. S-RCK не заменяется и не пересчитывается (θ̂ месяцев — из `R/rck.parquet`).
Только импорт `r_walk`, `r_loss`, `cm_layers`, `w1_reg` (без правок).
Правило U_k, k = (k_L, k_S): группы L = (th_c0, th_p0), S = (gam_c, gam_p, th_c1, th_p1); ϑ = 0 до месяца m₀ (2020-08-03); при m ≥ m₀ ϑ_m = ϑ_{m−1} + k_g·(θ̂_m − ϑ_{m−1}),
ветки k_g = 1 ⇒ θ̂ побитно, k_g = 0 ⇒ ϑ_{m−1}; ϑ ≡ 0 ⇒ C = cfg8 (копия), иначе C = exp(`RL.predict_lnc([ϑ], view(дни месяца))`) — тем же путём, что `r_walk.fit_month`.
Обучение k (W2-J1, J1c) в D_m: Q_m — закрытые пары (`RL.pool_of`, t⁺ ≤ D_m) с d ≥ m₀, по t⁺; включение |Q_m| ≥ 504; L(k; T) = mean_T ρ_κ(ln RV − ln F^fr(k) − ln m_T), (c, m) = `RL.clip_stats(x0, T)`;
сетка 𝒦 = {0; ¼; ½; ¾; 1}², ничья — больший k_L, затем больший k_S. J1: блоки `W.blocks(Q_m)`, k̂_b по T_b, G_b = mean_{V_b}[ℓ(F^fr(k̂_b)) − ℓ(F^fr(1, 1))], допуск #{G_b < 0} ≥ 2, иначе k = (1, 1);
финал k_m = argmin L(k; Q_m). J1c — без допуска. J1a — ϑ_m = θ̂_{m₀} при m ≥ m₀ (без обновления). J1b — k = (½, ½) всегда. F = `cm_layers.layers(x, C, gap)["F"]` (W5 над X1 над новым C).
API: `IDS`, `GRID`, `ONE`, `FIXED`, `MIN_Q`, `START`; `load() -> Dat`; `path(dat, k)`, `frozen(dat)`, `c_of(dat, P)`, `lnffr(dat, C)`, `x0_of(dat, rv)`; `train_loss(lnf, rv, x0, T)`, `best_k(lnfs, rv, x0, T)`;
`decide(dat, i, lnfs, rv, x0, gate)` -> dict(k, adm, elig, G, nq); `series(dat, var, rv=None, lnfs=None) -> DataFrame`; `run(write=True)` — после регистрации. Проверки — `wj_chk.py`.
Запуск: python3 -W ignore -m models_v2.s18.wj_walk --run | --check (= wj_chk --all)"""
from __future__ import annotations

import torch  # noqa: F401  (первым: класс № 152)

import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import cm_layers as CL
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as W
from models_v2.s18 import w1_reg as WR

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[2]
RCK = ROOT / "data/regen/harj_struct/R/rck.parquet"
OUT = ROOT / "data/regen/harj_struct/W2/J"
NAMES = list(W.names("CK"))
GL, GS = (2, 3), (0, 1, 4, 5)
STEPS = (0.0, 0.25, 0.5, 0.75, 1.0)
GRID = sorted(((a, b) for a in STEPS for b in STEPS), key=lambda k: (-k[0], -k[1]))    # порядок = предпочтение при ничьей
ONE, FIXED, MIN_Q, START = (1.0, 1.0), (0.5, 0.5), 504, pd.Timestamp("2020-08-03")
IDS = {"J1": "W2-J1", "J1a": "W2-J1a", "J1b": "W2-J1b", "J1c": "W2-J1c"}
assert NAMES == ["gam_c", "gam_p", "th_c0", "th_p0", "th_c1", "th_p1"]


class Dat:
    def __init__(self, ctx, rk, months, th, i0):
        self.ctx, self.rk, self.months, self.th, self.i0 = ctx, rk, months, th, i0
        self.c8 = ctx.x["C"].to_numpy(float)
        self.d = pd.DatetimeIndex(ctx.x["d"])


def load() -> Dat:
    ctx, rk = W.make_ctx("CK"), pd.read_parquet(RCK)
    if not ((rk["d"].to_numpy() == ctx.x["d"].to_numpy()).all() and (rk["t_plus"].to_numpy() == ctx.x["t_plus"].to_numpy()).all()):
        raise SystemExit("rck.parquet и окно M: даты пар расходятся")
    months, th, act = W.month_bounds(ctx), [], []
    for a, b in months:
        seg = rk[NAMES].iloc[a:b].to_numpy(float)
        if not (seg == seg[0]).all() or rk["refit_R"].iloc[a:b].nunique() != 1:
            raise SystemExit("θ̂ S-RCK не постоянна внутри месяца %s" % rk["d"].iloc[a])
        th.append(seg[0])
        act.append(bool(rk["active"].iloc[a]))
    i0 = act.index(True)
    if pd.Timestamp(rk["d"].iloc[months[i0][0]]) != START:
        raise SystemExit("первый активный месяц R ≠ %s" % START.date())
    return Dat(ctx, rk, months, np.asarray(th), i0)


def path(dat: Dat, k) -> np.ndarray:
    out, prev = np.zeros_like(dat.th), np.zeros(dat.th.shape[1])
    for i in range(dat.i0, len(dat.th)):
        cur = prev.copy()
        for g, idx in ((k[0], GL), (k[1], GS)):
            for j in idx:
                cur[j] = dat.th[i, j] if g == 1.0 else (prev[j] if g == 0.0 else prev[j] + g * (dat.th[i, j] - prev[j]))
        out[i], prev = cur, cur
    return out


def frozen(dat: Dat) -> np.ndarray:
    out = np.zeros_like(dat.th)
    out[dat.i0:] = dat.th[dat.i0]
    return out


def c_of(dat: Dat, P) -> np.ndarray:
    C = dat.c8.copy()
    for i, (a, b) in enumerate(dat.months):
        if (P[i] == 0.0).all():
            continue
        C[a:b] = np.exp(RL.predict_lnc([P[i]], dat.ctx.view(dat.ctx.dp[a:b]), "CK"))
    return C


def lnffr(dat: Dat, C) -> np.ndarray:
    lv = dat.ctx.lv
    return (1.0 - lv.pi) * lv.lnb + lv.pi * np.log(C) + lv.bg


def x0_of(dat: Dat, rv) -> np.ndarray:
    return (torch.as_tensor(np.asarray(rv, float)) * torch.exp(-torch.as_tensor(dat.ctx.lnf0))).numpy()


def train_loss(lnf, rv, x0, T) -> float:
    c, m = RL.clip_stats(x0, T)
    u = torch.as_tensor(np.log(rv[T]) - lnf[T] - math.log(m))
    return float(RL.rho(u, c / m).mean())


def best_k(lnfs: dict, rv, x0, T) -> tuple:
    best, bl = None, math.inf
    for k in GRID:                       # строгое «<»: при равенстве остаётся раньше идущий (больший k_L, затем k_S)
        v = train_loss(lnfs[k], rv, x0, T)
        if v < bl:
            best, bl = k, v
    return best


def decide(dat: Dat, i: int, lnfs: dict, rv, x0, gate: bool = True) -> dict:
    a = dat.months[i][0]
    P = RL.pool_of("CK", dat.ctx.D, dat.ctx.x, a)
    Q = P[dat.d[P] >= START]
    out = dict(k=ONE, adm=False, elig=False, G=(math.nan,) * W.NB, nq=len(Q))
    if i < dat.i0 or len(Q) < MIN_Q:
        return out
    G = []
    for T, V in W.blocks(Q):
        kb = best_k(lnfs, rv, x0, T)
        G.append(float(RL.ell(rv[V], lnfs[kb][V]).mean() - RL.ell(rv[V], lnfs[ONE][V]).mean()))
    adm = sum(g < 0 for g in G) >= W.MIN_W
    out.update(elig=True, adm=adm, G=tuple(G), k=best_k(lnfs, rv, x0, Q) if (adm or not gate) else ONE)
    return out


def grid_c(dat: Dat) -> dict:
    return {k: c_of(dat, path(dat, k)) for k in GRID}


def series(dat: Dat, var: str, rv=None, cs: dict | None = None) -> pd.DataFrame:
    """rv — цель для обучения правила и слоя доверия (по умолчанию боевая RV пар); cs — готовые C сетки (`grid_c`)."""
    x = dat.ctx.x.copy()
    rv = x["rv"].to_numpy(float) if rv is None else np.asarray(rv, float)
    x["rv"] = rv
    n, nm = len(x), len(dat.months)
    kk, adm, elig, upd = np.ones((n, 2)), np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, int)
    if var == "J1a":
        C = c_of(dat, frozen(dat))
    elif var == "J1b":
        C = c_of(dat, path(dat, FIXED))
        for i in range(dat.i0, nm):
            a, b = dat.months[i]
            kk[a:b], upd[a] = FIXED, 1
    elif var in ("J1", "J1c"):
        cs = grid_c(dat) if cs is None else cs
        lnfs, x0 = {k: lnffr(dat, c) for k, c in cs.items()}, x0_of(dat, rv)
        C = dat.c8.copy()
        for i, (a, b) in enumerate(dat.months):
            r = decide(dat, i, lnfs, rv, x0, gate=(var == "J1"))
            C[a:b], kk[a:b], adm[a:b], elig[a:b] = cs[r["k"]][a:b], r["k"], r["adm"], r["elig"]
            upd[a] = int(r["k"] != ONE)
    else:
        raise ValueError(var)
    lay = CL.layers(x, C, dat.ctx.gap)
    return pd.DataFrame(dict(d=x["d"].to_numpy(), t_plus=x["t_plus"].to_numpy(), rv=rv, F=lay["F"].to_numpy(float), C=C, X1_R=lay["X1_V"].to_numpy(float),
                             pi=lay["pi"].to_numpy(float), beta_gap=lay["beta_gap"].to_numpy(float), k_L=kk[:, 0], k_S=kk[:, 1], adm=adm, elig=elig, upd=upd,
                             refit_R=dat.rk["refit_R"].to_numpy()))


def guard(write: bool = True) -> None:
    """Отказ ДО счёта и записи: строки W2-J* не в реестре (реестр до прогона) или выходы уже есть (без перезаписи)."""
    WR.use_wave("W2")
    for i in IDS.values():
        WR.require("J", i)
    have = sorted(p.name for p in OUT.rglob("*") if p.is_file()) if OUT.exists() else []
    if write and have:
        raise SystemExit("W2/J: выходы уже есть %s — перезапись отказана" % have)


def run(write: bool = True) -> dict:
    guard(write)
    dat = load()
    cs = grid_c(dat)
    fr = {IDS[v]: series(dat, v, cs=cs) for v in IDS}
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
        for i, df in fr.items():
            t = OUT / (i + ".parquet.tmp")
            df.to_parquet(t, index=False)
            t.replace(OUT / (i + ".parquet"))
    return fr


if __name__ == "__main__":
    if "--run" in sys.argv:
        t0 = time.time()
        print("W2-J: записано %s, %.0f с" % (sorted(run()), time.time() - t0))
    elif "--check" in sys.argv:
        from models_v2.s18 import wj_chk
        sys.exit(wj_chk.main(["--all"]))
    else:
        raise SystemExit("укажите --run или --check")
