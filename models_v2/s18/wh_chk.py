"""W2-H: проверки до расчёта (карточка, разд. «Проверки до счёта»; гейты `docs/otchety/harj_struct/W2/H/GATES.md`). Только чтение: ничего не пишет.
До регистрации — без потерь, QLIKE, λ, G на целях t⁺ D_M и без вспомогательных потерь на реальных барах: реальные данные — только состояния, ψ, C (без целей); подгонки — на синтетике `wh_syn`.
- grad: градиент torch = центральной разности (dyn с вспомогательной частью, stat), синтетика; nest: θ = 0 ⇒ ψ ≡ 0 побитно (dyn k1/rvp/perm, stat) ⇒ C = cfg8 ⇒ F = W5-G ≤ 1e-12; κ₀ = 0 ⇒ ψ = log1p(expm1(c_N)·Σw).
- pit: порча баров после D0 (боевой путь `wh_data.build`) не меняет ψ сессий ≤ D0 побитно; мутант «бар следующей сессии в состоянии» ловится.
- aux: вспомогательные сессии блоков T_b и финала ⊂ [2017-01-03; cut], нет сессий ≥ первого t⁺ V_b; дни пар обучения внутри; мутант «cut + 1 сессия» ловится (реальные даты, без потерь).
- perm: набор (y, m) дня и RV сохраняются, ψ stat (Q̄) — ≤ 1e-12, порядок меняется у ≥ 99 % дней; pos: ψ, C конечны и > 0 при случайных θ в границах (реальные входы, без целей), φ < 0,999.
- syn: известный ответ (подгонка вспомогательной задачи восстанавливает φ середины дня и κ₀; при κ₀ = 0 истинном κ̂₀ < 0,01; полная подгонка снижает потерю против θ = 0, φ̂_N > 0);
  PIT прохода на синтетике: порча баров и целей после D не меняет C месяца побитно; мутанты «пул + 1 пара» и «вспомогательная сессия + 1» ловятся.
- time: секунды одной подгонки (3 старта) на синтетике реального размера; walkpit, lh — только после регистрации.
Запуск: python3 -W ignore -m models_v2.s18.wh_chk --all | --grad | --nest | --pit | --aux | --perm | --pos | --syn | --time"""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)

import hashlib
import sys
import time

import numpy as np
import pandas as pd

from models_v2.s17.fwd_src import LAST_SESSION, Src
from models_v2.s18 import cm_layers as CL
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import w1_reg as REG
from models_v2.s18 import wh_data as WD
from models_v2.s18 import wh_model as WM
from models_v2.s18 import wh_syn as SY
from models_v2.s18 import wh_walk as WW

ROOT = WD.ROOT
ARCH = [ROOT / "data/regen/harj_struct/R/rck.parquet", ROOT / "data/regen/harj_struct/RD/rcd.parquet", ROOT / "data/regen/harj_x1/W5/w5g.parquet",
        ROOT / "data/regen/harj_deep/E1/x1.parquet", ROOT / "data/regen/harj_struct/W1/A/W1-A1.parquet", REG.CKPT, REG.TRIALS]
D0 = pd.Timestamp("2023-06-15")
_C: dict = {}


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "-"


def tree_sha(*dirs) -> dict:
    return {str(p): _sha(p) for d in dirs if d.exists() for p in sorted(d.rglob("*")) if p.is_file()}


def real() -> dict:
    if not _C:
        E = WW.env()
        _C.update(E=E, days=np.arange(len(E.ctx.x)))
    return _C


def rand_theta(kind: str, rng) -> np.ndarray:
    b = WM.bounds(kind, 0.5)
    return np.array([rng.uniform(lo, hi) for lo, hi in b])


def c_grad() -> list:
    st, bad = SY.sim(SY.TRUE, S=420, seed=1), []
    E = SY.fake_env(st, first=300)
    T = np.arange(len(E.pos_d))
    for kind, mu in (("dyn", 0.5), ("stat", 0.5), ("dyn", 0.0)):
        idx = np.arange(E.s0, len(st["K"]))
        B, pos = WM.Batch(st, idx, "k1"), np.searchsorted(idx, E.pos_d[T])
        th = rand_theta(kind, np.random.default_rng(7)) * 0.5 + np.array([np.mean(b) for b in WM.bounds(kind, mu)]) * 0.5
        th = np.clip(th, [b[0] for b in WM.bounds(kind, mu)], [b[1] for b in WM.bounds(kind, mu)])
        f = lambda x: float(WM.loss(torch.as_tensor(x), B, kind, mu, E.ctx.view(T), pos, 1e-2, 50.0, 1.0))
        v = torch.as_tensor(th).clone().requires_grad_(True)
        WM.loss(v, B, kind, mu, E.ctx.view(T), pos, 1e-2, 50.0, 1.0).backward()
        g, h = v.grad.numpy(), 1e-6
        num = np.array([(f(th + h * np.eye(len(th))[i]) - f(th - h * np.eye(len(th))[i])) / (2 * h) for i in range(len(th))])
        rel = float(np.max(np.abs(g - num)) / max(1e-8, float(np.max(np.abs(num)))))
        print("grad %s μ=%.1f: max |Δ|/max|g| = %.2e" % (kind, mu, rel))
        bad += [] if rel < 1e-6 else ["grad %s μ=%s: %.2e" % (kind, mu, rel)]
    return bad


def c_nest() -> list:
    E, bad = real()["E"], []
    days, x = real()["days"], real()["E"].ctx.x
    for kind, ref, perm in (("dyn", "k1", False), ("dyn", "rvp", False), ("dyn", "k1", True), ("stat", "k1", False)):
        psi = WM.psi_of(np.zeros(WM.KINDS[kind]), WM.Batch(E.st, E.pos_d[days], ref, perm), kind)
        bad += [] if np.array_equal(psi, np.zeros(len(days))) else ["nest %s %s perm=%s: ψ ≠ 0 (макс %.2e)" % (kind, ref, perm, np.max(np.abs(psi)))]
    c = np.where(E.okp, x["C"].to_numpy(float) * np.exp(np.zeros(len(days))), x["C"].to_numpy(float))
    lay = CL.layers(x, c, E.ctx.gap)
    w5 = pd.read_parquet(ROOT / "data/regen/harj_x1/W5/w5g.parquet")
    rel = float(np.max(np.abs(lay["F"].to_numpy() / w5["F"].to_numpy() - 1)))
    bad += [] if rel <= 1e-12 else ["nest: F(C = cfg8) ≠ W5-G, %.2e" % rel]
    rng = np.random.default_rng(3)
    B = WM.Batch(E.st, E.pos_d[days], "k1")
    for _ in range(3):
        th = rand_theta("dyn", rng)
        th[2] = 0.0
        psi = WM.psi_of(th, B, "dyn")
        ref = np.log1p(np.expm1(th[6]) * B.w.numpy().sum(1))
        bad += [] if np.max(np.abs(psi - ref)) <= 1e-15 else ["off: ψ ≠ log1p(expm1(c_N)·Σw), %.2e" % np.max(np.abs(psi - ref))]
        th[2] = 0.05                                                            # нетавтологичность: включённая динамика меняет ψ
        bad += [] if np.std(WM.psi_of(th, B, "dyn") - psi) > 1e-4 else ["nest: при κ₀ > 0 ψ не меняется — проверка вложения тавтологична"]
    parts = [(a, b, WW._out(8, [], np.arange(a, b), x["C"].to_numpy(float)[a:b], 0)) for a, b in RW.month_bounds(E.ctx)]   # сборка боевым путём без подгонок
    for rid in ("W2-H1", "W2-H1c"):
        df = WW.assemble(E, rid, parts)
        rck = pd.read_parquet(WW.RW.R_DIR / "rck.parquet")
        bad += [] if all(np.array_equal(df[k].to_numpy(), rck[k].to_numpy()) for k in ("d", "t_plus", "rv")) else ["nest-asm %s: d, t_plus, rv ≠ rck побитно" % rid]
        bad += [] if np.array_equal(df["F"].to_numpy(), w5["F"].to_numpy()) else ["nest-asm %s: F ≠ W5-G побитно" % rid]
    print("nest: дней %d; F(cfg8)/W5-G − 1 ≤ %.2e; κ₀ = 0 — 3 случайных θ; сборка при θ = 0 — F = W5-G побитно" % (len(days), rel))
    return bad


def _corrupt(bars: pd.DataFrame, d0) -> pd.DataFrame:
    b = bars.copy()
    late = b["begin"] > d0 + pd.Timedelta(hours=18, minutes=40)
    f = np.exp(np.random.default_rng(3).normal(0, 0.05, int(late.sum())))
    for c in ("open", "high", "low", "close"):
        b.loc[late, c] = b.loc[late, c].to_numpy(float) * f
    b.loc[late, "high"] = b.loc[late, ["open", "high", "low", "close"]].max(axis=1)
    b.loc[late, "low"] = b.loc[late, ["open", "high", "low", "close"]].min(axis=1)
    return b


def c_pit() -> list:
    E, bad = real()["E"], []
    src = Src()
    bars = src.bars("SBER", LAST_SESSION)
    st2 = WD.build(_corrupt(bars, D0), src.index_days(LAST_SESSION))
    n = int((E.st["dates"] <= D0).sum())
    idx = np.arange(E.s0, n)
    bad += [] if np.array_equal(st2["dates"][:n], E.st["dates"][:n]) else ["pit: даты сессий ≤ D0 изменились"]
    rng = np.random.default_rng(5)
    for kind, ref in (("dyn", "k1"), ("dyn", "rvp"), ("stat", "k1")):
        th = rand_theta(kind, rng)
        p1 = WM.psi_of(th, WM.Batch(E.st, idx, ref), kind)
        p2 = WM.psi_of(th, WM.Batch(st2, idx, ref), kind)
        bad += [] if np.array_equal(p1, p2) else ["pit %s %s: ψ сессий ≤ D0 изменилась от порчи баров после" % (kind, ref)]
    mut = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st2.items()}
    mut["y"] = np.vstack([st2["y"][1:], st2["y"][-1:]])                          # мутант: бары следующей сессии в состоянии дня
    mut["pr"] = np.vstack([st2["pr"][1:], st2["pr"][-1:]])
    th = rand_theta("dyn", rng)
    m1 = WM.psi_of(th, WM.Batch({**E.st, "y": np.vstack([E.st["y"][1:], E.st["y"][-1:]]), "pr": np.vstack([E.st["pr"][1:], E.st["pr"][-1:]])}, idx, "k1"), "dyn")
    m2 = WM.psi_of(th, WM.Batch(mut, idx, "k1"), "dyn")
    bad += [] if not np.array_equal(m1, m2) else ["pit: мутант «бар следующей сессии» не ловится"]
    print("pit: порча баров после %s, сессий ≤ D0 с 2017 — %d; мутант ловится %s" % (D0.date(), len(idx), not np.array_equal(m1, m2)))
    return bad


def c_aux() -> list:
    E, bad, k = real()["E"], [], 0
    dates = E.st["dates"]
    for a, _ in RW.month_bounds(E.ctx):
        P = RL.pool_of("CK", E.ctx.D, E.ctx.x, a)
        P = P[E.okp[P]]
        if len(P) < RW.MIN_POOL:
            continue
        for T, Vb in RW.blocks(P) + [(P, None)]:
            s = WW.cut_sessions(E, T)
            cut = E.tp[T].max()
            ok = dates[s].max() <= cut and dates[s].min() >= WW.AUX0 and np.isin(E.pos_d[T], s).all()
            ok = ok and (Vb is None or dates[s].max() < E.tp[Vb].min())
            bad += [] if ok else ["aux %s: выборка вне [2017-01-03; cut]" % E.ctx.x["d"].iloc[a].date()]
            if Vb is not None:
                s_mut = np.r_[s, s[-1] + 1]                                    # мутант «закрыто + 1»: сессия после cut — тот же детектор
                k += int(not (dates[s_mut].max() <= cut))
    n = sum(1 for a, _ in RW.month_bounds(E.ctx) if (lambda P: len(P[E.okp[P]]))(RL.pool_of("CK", E.ctx.D, E.ctx.x, a)) >= RW.MIN_POOL)
    bad += [] if k == 3 * n else ["aux: мутант «cut + 1» пойман в %d из %d блоков" % (k, 3 * n)]
    print("aux: активных месяцев %d, блоков %d, мутант пойман %d" % (n, 3 * n, k))
    return bad


def c_perm() -> list:
    E, bad = real()["E"], []
    i = E.pos_d[real()["days"]]
    B0, B1 = WM.Batch(E.st, i, "k1"), WM.Batch(E.st, i, "k1", perm=True)
    y0, y1, pr = B0.y.numpy(), B1.y.numpy(), E.st["pr"][i]
    same = all(np.array_equal(np.sort(y0[r][pr[r]]), np.sort(y1[r][pr[r]])) for r in range(len(i)))
    bad += [] if same and np.allclose(y1.sum(1), y0.sum(1), rtol=1e-12, atol=0) else ["perm: набор y дня или RV изменились"]
    ok_l = np.array_equal(np.sort(B0.lv.numpy(), 1), np.sort(B1.lv.numpy(), 1))
    bad += [] if ok_l else ["perm: набор m дня изменился"]
    th = rand_theta("stat", np.random.default_rng(9))
    d = float(np.max(np.abs(WM.psi_of(th, B0, "stat") - WM.psi_of(th, B1, "stat"))))
    bad += [] if d <= 1e-12 else ["perm: ψ stat (Q̄) изменилась, %.2e" % d]
    ch = float(np.mean([not np.array_equal(y0[r], y1[r]) for r in range(len(i))]))
    bad += [] if ch >= 0.99 else ["perm: порядок изменён лишь у %.3f дней" % ch]
    print("perm: дней %d, порядок изменён у %.4f, |Δψ stat| ≤ %.1e" % (len(i), ch, d))
    return bad


def c_pos() -> list:
    E, bad = real()["E"], []
    c8 = E.ctx.x["C"].to_numpy(float)
    rng = np.random.default_rng(11)
    for kind, ref in (("dyn", "k1"), ("dyn", "rvp"), ("stat", "k1")):
        B = WM.Batch(E.st, E.pos_d[real()["days"]], ref)
        for _ in range(4):
            th = rand_theta(kind, rng)
            C = c8 * np.exp(WM.psi_of(th, B, kind))
            bad += [] if np.isfinite(C).all() and (C > 0).all() else ["pos %s %s: C не конечен / ≤ 0 при θ %s" % (kind, ref, np.round(th, 3))]
    phi = WM.PHI_MAX / (1 + np.exp(-(8.0 + 5.0 * 0.5)))
    bad += [] if phi < 0.999 else ["pos: φ_max ≥ 0,999"]
    print("pos: 12 случайных θ в границах, φ_max = %.6f" % phi)
    return bad


def _fit_aux(B):
    """Только вспомогательная потеря (как θ_aux условия L-H), первый старт карточки."""
    from scipy.optimize import minimize

    def fun(x):
        v = torch.as_tensor(x).clone().requires_grad_(True)
        f = WM.forward(v, B, "dyn", True)[1].mean()
        f.backward()
        return float(f), v.grad.numpy().astype(float)
    return minimize(fun, WM.starts("dyn")[0], jac=True, method="L-BFGS-B", bounds=WM.bounds("dyn", 0.5), options=dict(maxiter=500, ftol=1e-10))


def c_syn() -> list:
    bad = []
    st = SY.sim(SY.TRUE, S=1100, seed=2)
    idx = np.arange(int(np.searchsorted(st["dates"], WW.AUX0)), len(st["K"]))
    B = WM.Batch(st, idx, "k1")
    E = SY.fake_env(st, first=300)
    T = np.arange(len(E.pos_d))
    pos = np.searchsorted(idx, E.pos_d[T])
    aux_only = lambda th: float(WM.forward(torch.as_tensor(th), B, "dyn", True)[1].mean())
    r = _fit_aux(B)
    phi = lambda th: WM.PHI_MAX / (1 + np.exp(-th[0]))
    print("syn aux: φ½ истина %.4f оценка %.4f; κ₀ истина %.3f оценка %.3f; ν %.2f / %.2f" % (phi(SY.TRUE), phi(r.x), SY.TRUE[2], r.x[2], SY.TRUE[4], r.x[4]))
    bad += [] if abs(phi(r.x) - phi(SY.TRUE)) < 0.02 and abs(r.x[2] - SY.TRUE[2]) < 0.02 and aux_only(r.x) < aux_only(np.zeros(8)) else ["syn: вспомогательная подгонка не восстанавливает φ, κ₀"]
    st0 = SY.sim(np.r_[SY.TRUE[:2], 0.0, SY.TRUE[3:5], 0.0, 0, 0], S=1100, seed=3)
    r0 = _fit_aux(WM.Batch(st0, idx, "k1"))
    print("syn κ₀ = 0: κ̂₀ = %.4f" % r0.x[2])
    bad += [] if r0.x[2] < 0.01 else ["syn: при κ₀ = 0 оценка %.4f ≥ 0,01" % r0.x[2]]
    c, m = RL.clip_stats(E.ctx.x0, T)
    runs = WM.fit(B, "dyn", 0.5, E.ctx.view(T), pos, 1e-3, c, m)
    k = WM.pick(runs)
    f0 = float(WM.loss(torch.zeros(8, dtype=torch.float64), B, "dyn", 0.5, E.ctx.view(T), pos, 1e-3, c, m))
    print("syn полная: потеря %.5f против θ = 0 %.5f; φ̂_N %.3f (истина %.2f); старты %s, выбран %d" % (runs[k][1], f0, runs[k][0][5], SY.TRUE[5], np.round([f for _, f in runs], 6).tolist(), k))
    bad += [] if runs[k][1] < f0 and runs[k][0][5] > 0 else ["syn: полная подгонка не лучше θ = 0 или φ̂_N ≤ 0"]
    return bad + _syn_walkpit(st, E)


def _syn_walkpit(st, E) -> list:
    bad, (a, b) = [], (700, 720)
    D = E.ctx.x["d"].iloc[a]
    P = np.flatnonzero(E.tp <= D)
    r0 = WW.fit_month(E, "W2-H1", P, np.arange(a, b), E.ctx.c8[a:b])
    st2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()}
    late = st["dates"] > E.ctx.x["d"].iloc[b - 1]                               # бары дней своего месяца — законный вход их прогноза; портятся сессии после
    st2["y"][late] *= np.exp(np.random.default_rng(4).normal(0, 1, st["y"][late].shape))
    E2 = SY.fake_env(st2, first=300)
    late_p = np.asarray(E.tp > D)                                               # цели пар с t⁺ > D
    E2.ctx.rv_all[late_p] *= 3.0
    E2.ctx.x0 = E2.ctx.rv_all / E2.ctx.c8
    r1 = WW.fit_month(E2, "W2-H1", P, np.arange(a, b), E.ctx.c8[a:b])
    eq = np.array_equal(r0["C"], r1["C"]) and r0["active"] == r1["active"]
    print("syn walkpit: пул %d, активен %s, λ* %s, C месяца не изменился от порчи будущего: %s" % (len(P), r0["active"], r0["lam"], eq))
    bad += [] if eq and r0["active"] else ["syn walkpit: C изменился от порчи будущего или месяц не активен"]
    days, c0 = np.arange(a, b), E.ctx.c8[a:b]
    off, pm = WW.frozen_month(E, "W2-H1c", r0, days, c0), WW.frozen_month(E, "W2-H1d", r0, days, c0)
    B = WM.Batch(st, E.pos_d[days], "k1")
    ref = c0 * np.exp(np.log1p(np.expm1(r0["th"][6]) * B.w.numpy().sum(1)))
    bad += [] if np.allclose(off["C"], ref, rtol=1e-14, atol=0) else ["syn frozen: W2-H1c ≠ cfg8·e^{log1p(expm1(c_N)Σw)}"]
    bad += [] if np.isfinite(pm["C"]).all() and (pm["C"] > 0).all() and not np.array_equal(pm["C"], r0["C"]) else ["syn frozen: W2-H1d не конечен или = W2-H1"]
    bad += [] if np.array_equal(pm["th"], r0["th"]) and pm["lam"] == r0["lam"] else ["syn frozen: параметры W2-H1d ≠ W2-H1"]
    Pm = np.r_[P, P[-1] + 1]                                                    # мутант: пул «закрыто + 1»
    m0 = WW.fit_month(E, "W2-H1", Pm, np.arange(a, b), E.ctx.c8[a:b])
    m1 = WW.fit_month(E2, "W2-H1", Pm, np.arange(a, b), E.ctx.c8[a:b])
    bad += [] if not np.array_equal(m0["C"], m1["C"]) else ["syn walkpit: мутант «пул + 1» не ловится"]
    st3 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()}
    after = st["dates"] > D                                                     # для θ месяца будущее — всё после D (cut финала)
    st3["y"][after] *= np.exp(np.random.default_rng(6).normal(0, 1, st["y"][after].shape))
    idx = WW.cut_sessions(E, P)
    c, m = RL.clip_stats(E.ctx.x0, P)
    fit = lambda s_, ix: WM.fit(WM.Batch(s_, ix, "k1"), "dyn", 0.5, E.ctx.view(P), np.searchsorted(ix, E.pos_d[P]), 1e-3, c, m)[0][0]
    hon = [fit(s_, idx) for s_ in (st, st3)]
    idx_m = np.r_[idx, idx[-1] + 1]                                              # мутант: вспомогательная сессия после cut
    mut = [fit(s_, idx_m) for s_ in (st, st3)]
    bad += [] if np.array_equal(hon[0], hon[1]) else ["syn walkpit: θ финала изменился от порчи баров после D"]
    bad += [] if not np.array_equal(mut[0], mut[1]) else ["syn walkpit: мутант «вспомогательная сессия + 1» не ловится"]
    print("syn walkpit: θ финала не зависит от баров после D: %s; мутанты ловятся: пул + 1 %s, сессия + 1 %s"
          % (np.array_equal(hon[0], hon[1]), not np.array_equal(m0["C"], m1["C"]), not np.array_equal(mut[0], mut[1])))
    return bad


def c_time() -> list:
    st = SY.sim(SY.TRUE, S=2500, seed=5)
    E = SY.fake_env(st, first=900)
    T = np.arange(len(E.pos_d))
    c, m = RL.clip_stats(E.ctx.x0, T)
    t0 = time.time()
    WW.fit_set(E, "W2-H1", T, 1e-2, c, m)
    s = time.time() - t0
    print("time: подгонка W2-H1 (3 старта), сессий %d, пар %d: %.1f с" % (len(WW.cut_sessions(E, T)), len(T), s))
    return [] if s <= 12.0 else ["time: %.1f с > 12 с (2 × оценки карточки)" % s]


PIT_M = ("2021-03-01", "2024-09-02")
LH_END = pd.Timestamp("2020-07-31")


def c_walkpit() -> list:
    """После регистрации: PIT прохода на реальном пути (потери на целях пула — законная подгонка зарегистрированного ряда)."""
    import copy

    from models_v2.s18 import r_walk_ctx as RC
    REG.require("H", "W2-H1")
    E, bad = real()["E"], []
    src = Src()
    bars = src.bars("SBER", LAST_SESSION)
    bounds = dict(RW.month_bounds(E.ctx))
    xd, c8 = pd.DatetimeIndex(E.ctx.x["d"]), E.ctx.x["C"].to_numpy(float)
    for a in [a for a in bounds if str(xd[a].date()) in PIT_M]:
        e, D = bounds[a], xd[a]
        P = RL.pool_of("CK", E.ctx.D, E.ctx.x, a)
        r0 = WW.fit_month(E, "W2-H1", P, np.arange(a, e), c8[a:e])
        st2 = WD.build(_corrupt(bars, xd[e - 1]), src.index_days(LAST_SESSION))
        st2["dates"] = pd.DatetimeIndex(st2["dates"])
        Dat = copy.copy(E.ctx.D)
        late = np.asarray(pd.DatetimeIndex(E.ctx.x["t_plus"]) > D)
        Dat.rv = np.where(late, E.ctx.D.rv * np.exp(np.random.default_rng(5).normal(0, 1, len(late))), E.ctx.D.rv)
        E2 = WW.env(st2, RC.Ctx("CK", Dat, E.ctx.lv, E.ctx.x, E.ctx.gap))
        r1 = WW.fit_month(E2, "W2-H1", RL.pool_of("CK", E2.ctx.D, E2.ctx.x, a), np.arange(a, e), c8[a:e])
        bad += [] if np.array_equal(r0["C"], r1["C"]) else ["walkpit %s: C изменился от порчи будущего" % D.date()]
        bad += [] if np.isfinite(r0["C"]).all() and (r0["C"] > 0).all() else ["walkpit %s: C не конечен или ≤ 0" % D.date()]
        Pm = RL.pool_of("CK", E.ctx.D, E.ctx.x, e)
        m0 = WW.fit_month(E, "W2-H1", Pm, np.arange(a, e), c8[a:e])
        m1 = WW.fit_month(E2, "W2-H1", Pm, np.arange(a, e), c8[a:e])
        bad += [] if not np.array_equal(m0["C"], m1["C"]) else ["walkpit %s: мутант «пул D+1» не ловится" % D.date()]
        print("walkpit %s: пул %d, активен %s; мутант ловится %s" % (D.date(), len(P), r0["active"], not np.array_equal(m0["C"], m1["C"])))
    return bad


def c_lh() -> list:
    """После регистрации, до счёта рядов: условие L-H по θ_aux (только вспомогательная потеря, сессии 2017-01-03…2020-07-31), без потерь на RV t⁺."""
    REG.require("H", "W2-H1")
    E = real()["E"]
    idx = np.arange(E.s0, int(np.searchsorted(E.st["dates"], LH_END, side="right")))
    th = _fit_aux(WM.Batch(E.st, idx, "k1")).x
    B = WM.Batch(E.st, E.pos_d[real()["days"]], "k1")
    Q, Qb = WM.end_state(th, B, "dyn"), WM.end_state(np.array([th[4], 0, 0, 0, 0]), B, "stat")
    s = E.st["s_ya"][E.pos_d[real()["days"]]]
    ok = E.okp & np.isfinite(Q) & np.isfinite(Qb) & np.isfinite(s)
    c1 = float(np.corrcoef(Q[ok], Qb[ok])[0, 1])
    c2 = float(np.corrcoef(Q[ok] - Qb[ok], s[ok])[0, 1])                      # s_d Y-A уже логарифм доли (`x1_ya_feat.day_features`): ln s_d карточки = s_d
    phi = WM.PHI_MAX / (1 + np.exp(-(th[0] + th[1] * WM.TAU.numpy())))
    v = c1 < 0.95 and abs(c2) < 0.9 and phi.max() < 0.999 and th[2] > 1e-3
    print("L-H: θ_aux %s; дней %d; corr(Q, Q̄) = %.4f (< 0,95); corr(Q − Q̄, ln s_d) = %.4f (|·| < 0,9); max φ_j = %.5f; κ₀ = %.4f -> условие %s"
          % (np.round(th, 4).tolist(), int(ok.sum()), c1, c2, phi.max(), th[2], "ИСТИННО" if v else "ЛОЖНО"))
    return []


STEPS = {"grad": c_grad, "nest": c_nest, "pit": c_pit, "aux": c_aux, "perm": c_perm, "pos": c_pos, "syn": c_syn, "time": c_time}


def main(argv) -> int:
    arch0 = {str(p): _sha(p) for p in ARCH}
    own = (ROOT / "data/regen/harj_struct/W2/H", ROOT / "docs/otchety/harj_struct/W2/H")
    t0 = tree_sha(*own)
    after = {"walkpit": c_walkpit, "lh": c_lh}                                 # только после регистрации (сторож w1_reg.require)
    names = list(STEPS) if "--all" in argv else [a[2:] for a in argv if a[2:] in STEPS or a[2:] in after]
    if not names:
        raise SystemExit("укажите --all или " + " | ".join("--" + k for k in list(STEPS) + list(after)))
    STEPS.update(after)
    bad = []
    for k in names:
        b = STEPS[k]()
        print("%s: %s" % (k, "ok" if not b else "FAIL " + "; ".join(b)), flush=True)
        bad += b
    bad += [] if {str(p): _sha(p) for p in ARCH} == arch0 else ["ro: архивные ряды / реестр изменились"]
    bad += [] if tree_sha(*own) == t0 else ["ro: проверка изменила файлы W2/H"]
    print("wh_chk: %s" % ("ok" if not bad else "FAIL %d: %s" % (len(bad), "; ".join(bad))))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
