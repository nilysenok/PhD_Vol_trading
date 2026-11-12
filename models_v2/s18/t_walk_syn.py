"""W.G6 (`t_walk --synth`, S_T_SPEC разд. 11.3): синтетика на признаках и θ_R (RV реальной ленты не используется — RV = F·Z, Z — лог-нормальная σ = 0,5 со средним 1 + 1 % скачков ×30).
(а) нулевой сигнал: RV = F_fr·Z (F_fr — выпущенный уровень S-RCK под замороженными π, β): QLIKE вне выборки S-RCKT − S-RCK ≤ +0,1 % по дням месяцев переоценки;
(б) заложенный δ* = 0,5 (δ1 = 0): RV = F(δ*)·Z, медиана δ̂0 по 20 переоценкам ∈ [0,35; 0,65]. Месяцы — 20 равноотстоящих из активных (75)."""
from __future__ import annotations

import torch  # noqa: I001  (класс № 152: torch первым)

import numpy as np

from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import t_model as TM
from models_v2.s18 import t_walk as TW
from models_v2.s18.t_walk_chk import _noise, feat

K = 20


def _months(ctx) -> list:
    act = [(a, b) for a, b in RW.month_bounds(ctx) if len(RL.pool_of("CK", ctx.D, ctx.x, a)) >= TW.MIN_POOL]
    return [act[i] for i in np.unique(np.linspace(0, len(act) - 1, K).round().astype(int))]


def _run(ctx, months) -> list:
    c0 = ctx.rck["C"].to_numpy(float)
    return [(a, b, TW.fit_month(ctx, "T", RL.pool_of("CK", ctx.D, ctx.x, a), ctx.dp[a:b], c0[a:b])) for a, b in months]


def synth(seed: int = 0) -> list:
    ctx, rng = TW.make_ctx("rckt", feat()), np.random.default_rng(seed)
    z, months = _noise(len(ctx.rv), rng), _months(ctx)
    ctxA = ctx.with_rv(np.exp(ctx.lnf0) * z)
    qt = qr = 0.0
    parts = _run(ctxA, months)
    for a, b, r in parts:
        V = ctxA.view(np.arange(a, b))
        lt = RL.ln_f(torch.as_tensor(np.log(r["C"])), V).numpy()
        qt, qr = qt + RL.ell(ctxA.rv[a:b], lt).sum(), qr + RL.ell(ctxA.rv[a:b], ctxA.lnf0[a:b]).sum()
    da = 100.0 * (qt / qr - 1.0)
    print("(а) нулевой сигнал, %d месяцев: QLIKE S-RCKT − S-RCK вне выборки = %+.4f %% (порог ≤ +0,1 %%); λ* ≠ 0 в %d месяцах" % (len(parts), da, sum(r["lam"] > 0 for _, _, r in parts)))
    V = ctx.view(np.arange(len(ctx.rv)))
    lnf = RL.ln_f(TM.lnc_of(torch.tensor([0.5, 0.0], dtype=torch.float64), V, "T"), V).numpy()
    pb = _run(ctx.with_rv(np.exp(lnf) * z), months)
    d0 = [float(r["theta"][0]) for _, _, r in pb]
    med = float(np.median(d0))
    print("(б) δ* = 0,5, δ1 = 0, %d переоценок: медиана δ̂0 = %.4f (допуск [0,35; 0,65]); λ* ≠ 0 в %d" % (len(pb), med, sum(r["lam"] > 0 for _, _, r in pb)))
    return ["(а) Δ = %+.4f %% > +0,1 %%" % da] * (da > 0.1) + ["(б) медиана δ̂0 = %.4f вне [0,35; 0,65]" % med] * (not 0.35 <= med <= 0.65) + ["(б) переоценок %d < 20" % len(pb)] * (len(pb) < K)
