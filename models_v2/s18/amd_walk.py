"""AMD (Ж-269 п. 2; `docs/otchety/harj_struct/AMD_PLAN.md`, разд. 3, 7.1): помесячные проходы ступеней лестницы на синтетике К2.
Статус: DIAGNOSTIC. Ничего прежнего не правится: L3 — `r_walk.walk_variant(spec=("CK","R","blocks"))`; слои и сборка — `r_walk.assemble`.
Публичное API:
- `LAM_FIX` (λ_fix; предварительно 0,1 — мода пробы, окончательно по правилу разд. 3.3 в `amd_tab`), `steps(lam_fix) -> {id: (потеря, λ, правило)}`, `STEPS = steps(LAM_FIX)`;
  потеря: "plain" | "R" | "Rm1"; правило: "fixed" (всегда допуск, θ при заданном λ) | "blocks" («2 из 3», ничья — больший λ; поле λ не используется) | "blocks_tie" (ничья — меньший λ);
  соседние ступени отличаются ровно одним полем: L0→L1 потеря, L1→L2 λ, L2→L3 правило; L0→P1 λ, P1→L2 потеря;
- `month_fixed(ctx, P, days, c0, mode, lam)` — словарь схемы `r_walk.fit_month` без `choose`; `decide_small(G, rule)`, `choose_tie(ctx, P, mode, rule, decide)`, `month_tie(...)` (D-tie);
- `step_parts(step, ctx, positions) -> [(a, b, dict)]`, `walk_step(step, ctx, positions=None) -> DataFrame` (колонки `r_walk.assemble`: F_fr, X1_R, F, lam, active, gam_*).
Запуск: `python3 -W ignore -m models_v2.s18.amd_walk --check-steps | --check-nest | --probe STEP r` (только чтение)."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
from models_v2.s18 import amd_guard as G

G.install()     # первой строкой входа, до любого чтения parquet

import contextlib
import io
import sys
import time

import numpy as np

from models_v2.s18 import amd_world as AW
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW

torch.set_num_threads(1)
LAM_FIX = 0.1
FIELDS = ("mode", "lam", "rule")


def steps(lam_fix: float = LAM_FIX) -> dict:
    other = [lam for lam in RL.GRID if lam != lam_fix]
    return {"L0": ("plain", 0.0, "fixed"), "L1": ("R", 0.0, "fixed"), "L2": ("R", lam_fix, "fixed"), "L3": ("R", lam_fix, "blocks"), "P1": ("plain", lam_fix, "fixed"),
            "D-l1": ("R", other[0], "fixed"), "D-l2": ("R", other[1], "fixed"), "D-m": ("Rm1", 0.0, "fixed"), "D-tie": ("R", lam_fix, "blocks_tie")}


STEPS = steps()


def month_fixed(c, P, days, c0, mode: str, lam: float) -> dict:
    nan = float("nan")
    out = dict(active=False, lam=nan, w=(nan,) * 3, G=np.full((3, RW.NB), nan), c=nan, m=nan, n_train=len(P), theta=np.zeros(RL.n_par("CK")), C=np.asarray(c0, float).copy())
    if len(P) < RW.MIN_POOL:
        return out
    cc, mm = RW.stats_of(c.x0_train, P, mode)
    th = RL.fit_r(c.view_train(P), "CK", lam, cc, mm, RW.LOSS_MODE[mode])
    out.update(active=True, lam=lam, c=cc, m=mm, theta=np.mean(th, axis=0), C=np.exp(RL.predict_lnc(th, c.view(days), "CK")))
    return out


def decide_small(G_: dict, rule: str) -> tuple:
    """Копия `r_walk.decide` для rule = "blocks" с ничьей в пользу МЕНЬШЕГО λ."""
    w = {lam: sum(g < 0 for g in G_[lam]) for lam in RW.LAMS}
    ok = [lam for lam in RW.LAMS if w[lam] >= RW.MIN_W]
    return (min(lam for lam in ok if w[lam] == max(w[k] for k in ok)) if ok else 0.0), w


def choose_tie(ctx, P, mode: str, rule: str = "blocks", decide=decide_small) -> tuple:
    """Копия `r_walk.choose` (тот же цикл блоков, c, m, подгонка), правило выбора — `decide`; при `decide = r_walk.decide` — побитно `r_walk.choose`."""
    bl = RW.blocks(P) if rule == "blocks" else RW.blocks(P)[-1:]
    G_ = {lam: [] for lam in RW.LAMS}
    for T, Vb in bl:
        c, m, VT, VV = *RW.stats_of(ctx.x0_train, T, mode), ctx.view_train(T), ctx.view(Vb)
        base = float(RL.ell(ctx.rv[Vb], ctx.lnf0[Vb]).mean())
        for lam in RW.LAMS:
            th = RL.fit_r(VT, ctx.arch, lam, c, m, RW.LOSS_MODE[mode], corr=ctx.corr(T))
            lnf = RL.ln_f(torch.as_tensor(RL.predict_lnc(th, VV, ctx.arch)), VV).numpy()
            G_[lam].append(float(RL.ell(ctx.rv[Vb], lnf).mean()) - base)
    lam, w = decide(G_, rule)
    return lam, w, G_


def month_tie(ctx, P, days, c0, mode: str, rule: str = "blocks", decide=decide_small) -> dict:
    """Копия `r_walk.fit_month` с `choose_tie`."""
    nan = float("nan")
    out = dict(active=False, lam=nan, w=(nan,) * 3, G=np.full((3, RW.NB), nan), c=nan, m=nan, n_train=len(P), theta=np.zeros(RL.n_par(ctx.arch)), C=np.asarray(c0, float).copy())
    if len(P) < RW.MIN_POOL:
        return out
    lam, w, G_ = choose_tie(ctx, P, mode, rule, decide)
    cm = RW.stats_of(ctx.x0_train, P, mode)
    out.update(active=True, lam=lam, w=tuple(w[k] for k in RW.LAMS), c=cm[0], m=cm[1])
    for i, k in enumerate(RW.LAMS):
        out["G"][i, RW.NB - len(G_[k]):] = G_[k]
    if lam > 0.0:
        th = RL.fit_r(ctx.view_train(P), ctx.arch, lam, out["c"], out["m"], RW.LOSS_MODE[mode], corr=ctx.corr(P))
        out.update(theta=np.mean(th, axis=0), C=np.exp(RL.predict_lnc(th, ctx.view(days), ctx.arch)))
    return out


def step_parts(step: str, ctx, positions=None, table=None) -> list:
    mode, lam, rule = (table or STEPS)[step]
    if rule == "blocks":
        with contextlib.redirect_stdout(io.StringIO()):
            return RW.walk_variant("rck", ctx, positions=positions, spec=("CK", mode, "blocks"))
    c8, parts = ctx.x["C"].to_numpy(float), []
    for a, b in RW.month_bounds(ctx):
        if positions is not None and a not in positions:
            continue
        P = RL.pool_of("CK", ctx.D, ctx.x, a)
        r = month_fixed(ctx, P, ctx.dp[a:b], c8[a:b], mode, lam) if rule == "fixed" else month_tie(ctx, P, ctx.dp[a:b], c8[a:b], mode)
        parts.append((a, b, r))
    return parts


def walk_step(step: str, ctx, positions=None, table=None):
    return RW.assemble("rck", ctx, step_parts(step, ctx, positions, table))


def _months() -> list:
    w = AW.world()
    ms = [a for a, _ in RW.month_bounds(w["cs"]["AM"])]
    act = [a for a in ms if w["n_pool"][a] >= RW.MIN_POOL]
    return act, ms


def diff_fields(a: tuple, b: tuple) -> list:
    return [f for f, u, v in zip(FIELDS, a, b) if u != v]


def check_steps() -> list:
    bad = []
    for u, v, f in (("L0", "L1", "mode"), ("L1", "L2", "lam"), ("L2", "L3", "rule"), ("L0", "P1", "lam"), ("P1", "L2", "mode")):
        if diff_fields(STEPS[u], STEPS[v]) != [f]:
            bad.append("%s→%s: отличаются %s, ожидалось [%s]" % (u, v, diff_fields(STEPS[u], STEPS[v]), f))
    act, _ = _months()
    c, calls, orig = AW.ctx("AM", AW.y_of("mem", 0)), [], RL.fit_r

    def spy(V, arch, lam, cc, m, mode="R", *a, **k):
        calls.append((mode, lam))
        return orig(V, arch, lam, cc, m, mode, *a, **k)
    RL.fit_r = spy
    try:
        for s in ("L0", "L1", "L2", "P1", "D-l1", "D-l2", "D-m", "L3", "D-tie"):
            calls.clear()
            step_parts(s, c, positions=[act[0]])
            mode, lam, rule = STEPS[s]
            want = [(RW.LOSS_MODE[mode], lam)] if rule == "fixed" else None
            if want is not None and calls != want:
                bad.append("%s: fit_r %s ≠ объявленному %s" % (s, calls, want))
            if want is None and not (calls and all(m == RW.LOSS_MODE[mode] and l in RW.LAMS for m, l in calls)):
                bad.append("%s: fit_r вне (mode, сетка): %s" % (s, sorted(set(calls))))
    finally:
        RL.fit_r = orig
    return bad


def _same(p: dict, q: dict) -> bool:
    return p.keys() == q.keys() and all(np.array_equal(np.asarray(p[k], float), np.asarray(q[k], float), equal_nan=True) for k in p)


def check_nest() -> list:
    bad, (act, _) = [], _months()
    c = AW.ctx("AM", AW.y_of("mem", 0))
    c8, mb = c.x["C"].to_numpy(float), dict(RW.month_bounds(c))
    for a in (act[0], act[len(act) // 2], act[-1]):
        P, days = RL.pool_of("CK", c.D, c.x, a), c.dp[a:mb[a]]
        ref = RW.fit_month(c, P, days, c8[a:mb[a]], "R", "blocks")
        if not _same(step_parts("L3", c, [a])[0][2], ref):
            bad.append("L3 ≠ r_walk.fit_month (месяц %d)" % a)
        if not _same(month_tie(c, P, days, c8[a:mb[a]], "R", "blocks", RW.decide), ref):
            bad.append("month_tie(decide = r_walk.decide) ≠ r_walk.fit_month (месяц %d)" % a)
        t, r_ = choose_tie(c, P, "R", "blocks", RW.decide), RW.choose(c, P, "R", "blocks")
        if t[0] != r_[0] or t[1] != r_[1] or not _same({str(l): t[2][l] for l in t[2]}, {str(l): r_[2][l] for l in r_[2]}):
            bad.append("choose_tie(decide = r_walk.decide) ≠ r_walk.choose (месяц %d)" % a)
    return bad


def probe(step: str, r: int) -> list:
    if step not in STEPS:
        raise SystemExit("amd_walk: ступень %r не из %s" % (step, list(STEPS)))
    y, t0 = AW.y_of("mem", r), time.time()
    df = walk_step(step, AW.ctx("AM", y))
    m = df["active"].to_numpy()
    q, qf = (RL.ell(y[m], np.log(df[k].to_numpy())[m]).mean() for k in ("F", "F_fr"))
    mo = df[m].groupby("refit_R")[["lam", "gam_c", "gam_p"]].first()
    print("%s r=%d: проход %.1f с; Q_F %.6f, Q_fr %.6f; λ* (доли) %s; γ̂ медиана (%.3f, %.3f); месяцев %d" % (step, r, time.time() - t0, q, qf, mo["lam"].value_counts(normalize=True).round(3).to_dict(), mo["gam_c"].median(), mo["gam_p"].median(), len(mo)))
    return [] if np.isfinite([q, qf]).all() and not G.leaked() else ["Q не конечны или READ_LOG с rv"]


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    cmds = {"--check-steps": check_steps, "--check-nest": check_nest}
    if len(a) == 3 and a[0] == "--probe":
        bad = probe(a[1], int(a[2]))
        print("--probe: %s" % ("ok" if not bad else "FAIL " + "; ".join(bad)))
        return 1 if bad else 0
    if len(a) != 1 or a[0] not in cmds:
        print("usage: python3 -W ignore -m models_v2.s18.amd_walk --check-steps | --check-nest | --probe STEP r")
        return 2
    bad = cmds[a[0]]()
    print("%s: %s" % (a[0], "ok" if not bad else "FAIL " + "; ".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
