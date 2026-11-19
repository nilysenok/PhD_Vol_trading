"""W15-WP, синтетика условий допуска (карточка `docs/otchety/harj_struct/W15/WP/CARD.md`, разд. 7–8). Только синтетика над W9 (реальные календарь, W9, D/RV; поле rv — сценарий).
Миры: нуль (`wk_syn.null`), стационарный эффект по D/RV (`wwp_walk.eff`), неоднородный — знак эффекта обращён в блоках D_M k ≡ 2 (mod 3) (`wwp_walk.het`). Ряды: W15-WP1 (γ = 0,5) и контроль γ = 0 (= W15-DRr).
- `null(D, seeds, res)`: A-B8 (первые 5) и A-B8w (все) — средняя цена WP1 к W9 на активных датах вне маски, %; справочно — γ = 0 и «доля слабых по контролю» (вклад отбора по контролю).
- `eff(D, seeds, res)`: A-NZ — доля оракула (q̄_W9 − q̄)/(q̄_W9 − q̄_orc) по средним сценария ≥ 0,40 и q̄ < q̄_W9; справочно — R²_shape, sd(ln A)/sd(g), γ = 0.
- `het(D, seeds, res)`: A-WP — D̄_rev(·) = средняя по реализациям средней разности L(Y, F) − L(Y, W9) на активных датах обращённых блоков; знаменатель D̄_rev(γ = 0) > 0 и t ≥ 3;
  доля (D̄_rev(γ = 0) − D̄_rev(WP1))/D̄_rev(γ = 0) ≥ 0,40; справочно — цена q̄(WP1) − q̄(γ = 0), доли оракула, слабые по контролю, пути решателя.
- `syn(D, cfg)` -> (bad, res). Все пороги — константы модуля (до запуска; `SEEDS.md`)."""
from __future__ import annotations

import numpy as np

from models_v2.s18 import wk_syn as KS
from models_v2.s18 import wwp_walk as PW

B8_MAX, NZ_MIN, WP_MIN, T_MIN, N_B8 = 0.50, 0.40, 0.40, 3.0, 5
V1, VC = "wwp1", "ctl"


def _run(D: dict, v: str):
    return PW.assemble(D, v, PW.walk(D, v))


def _cost(Ds: dict, df) -> tuple:
    a, F = (df["active"] & ~df["masked"]).to_numpy(), df["F"].to_numpy()
    fin = bool(np.isfinite(F).all() and (F > 0).all())
    return 100.0 * (KS.qlike(Ds["rv"][a], F[a]) / KS.qlike(Ds["rv"][a], Ds["F0"][a]) - 1.0), fin, a


def _months(df) -> dict:
    m = df[df["active"]].groupby("refit").first()
    return dict(paths={k: int(x) for k, x in m["path"].value_counts().items()}, zero=float(np.mean(m["p1"].to_numpy() == 0.0)))


def null(D: dict, seeds, res: dict) -> list:
    bad, cost, wk = [], {V1: [], VC: []}, []
    for sd in seeds:
        Ds = KS.with_rv(D, KS.null(D, sd))
        dfs = {v: _run(Ds, v) for v in cost}
        for v, df in dfs.items():
            c, fin, _ = _cost(Ds, df)
            cost[v].append(c)
            bad += [] if fin else ["%s: F не конечен или ≤ 0 (нуль, seed %d)" % (v, sd)]
        wk.append(PW.weak(Ds["rv"], dfs[V1]["F"].to_numpy(), dfs[VC]["F"].to_numpy(), Ds["F0"]))
    for v, c in cost.items():
        c = np.array(c)
        nb = min(N_B8, len(c))
        g = c[: len(c) // nb * nb].reshape(-1, nb).mean(1)
        r = dict(b8=float(c[:nb].mean()), mean_all=float(c.mean()), n_all=len(c), sd=float(c.std(ddof=1)) if len(c) > 1 else 0.0, groups_over=int((g > B8_MAX).sum()), groups=len(g),
                 group_min=float(g.min()), group_max=float(g.max()), per_seed=[round(float(x), 6) for x in c])
        res["null_" + v] = r
        print("%s %s: B8 (seeds %d…%d) = %.3f %% (≤ %.2f); среднее по %d = %.3f %%; sd %.3f; групп по 5 с B8 > %.2f — %d из %d [min %.3f; max %.3f]"
              % ("A-B8/A-B8w" if v == V1 else "справочно", PW.VARS[v]["id"], seeds[0], seeds[nb - 1], r["b8"], B8_MAX, r["n_all"], r["mean_all"], r["sd"], B8_MAX, r["groups_over"],
                 r["groups"], r["group_min"], r["group_max"]))
        if v == V1:
            bad += [] if r["b8"] <= B8_MAX else ["A-B8 W15-WP1: %.3f %% > %.2f %%" % (r["b8"], B8_MAX)]
            bad += [] if r["mean_all"] <= B8_MAX else ["A-B8w W15-WP1: %.3f %% > %.2f %%" % (r["mean_all"], B8_MAX)]
    w = dict(weak_wp=float(np.nanmean([x["weak"] for x in wk])), weak_ctl=float(np.nanmean([x["weak_ctrl"] for x in wk])), n_weak=float(np.mean([x["n_weak"] for x in wk])))
    res["null_weak"] = w
    print("справочно [нуль]: слабые блоки по контролю (в среднем %.1f из 18): средняя d WP1 %.5f, γ = 0 %.5f — вклад отбора по контролю (сигнала нет)" % (w["n_weak"], w["weak_wp"], w["weak_ctl"]))
    return bad


def eff(D: dict, seeds, res: dict) -> list:
    bad, go = [], np.log(PW.oracle(D) / D["F0"])
    q, sh, sdr, lev, q0, qo, mo = {V1: [], VC: []}, {V1: [], VC: []}, {V1: [], VC: []}, {V1: [], VC: []}, [], [], {V1: [], VC: []}
    for sd in seeds:
        Ds = KS.with_rv(D, PW.eff(D, sd))
        for v in q:
            df = _run(Ds, v)
            _, fin, a = _cost(Ds, df)
            la, o = df["lnA"].to_numpy()[a], go[a]
            q[v].append(KS.qlike(Ds["rv"][a], df["F"].to_numpy()[a]))
            sh[v].append(1.0 - float(np.var(la - o)) / float(np.var(o)))
            sdr[v].append(float(np.std(la)) / float(np.std(o)))
            lev[v].append(float(np.mean(la - o)))
            mo[v].append(_months(df)["zero"])
            bad += [] if fin else ["%s: F не конечен или ≤ 0 (эффект, seed %d)" % (v, sd)]
        q0.append(KS.qlike(Ds["rv"][a], Ds["F0"][a]))
        qo.append(KS.qlike(Ds["rv"][a], (D["F0"] * np.exp(go))[a]))
    m0, mor = float(np.mean(q0)), float(np.mean(qo))
    for v in q:
        mv = float(np.mean(q[v]))
        r = dict(q_W9=m0, q_orc=mor, q=mv, share_oracle=(m0 - mv) / (m0 - mor), share_sd=float(np.std([(a0 - x) / (m0 - mor) for a0, x in zip(q0, q[v])], ddof=1)) if len(q0) > 1 else 0.0,
                 r2_shape=float(np.mean(sh[v])), r2_shape_min=float(np.min(sh[v])), sd_ratio_mean=float(np.mean(sdr[v])), sd_ratio_min=float(np.min(sdr[v])), level_err=float(np.mean(lev[v])),
                 vs_W9_pct=100 * (mv / m0 - 1), zero_months=float(np.mean(mo[v])))
        res["eff_" + v] = r
        print("%s [стационарный мир D/RV, %d реализ.] %s: доля оракула %.3f (sd %.3f); к W9 %.3f %%; R²_shape %.3f (min %.3f); sd(ln A)/sd(g) %.3f (min %.3f); ошибка уровня %+.4f; месяцев θ̂₁ = 0 — %.3f"
              % ("A-NZ" if v == V1 else "справочно", len(seeds), PW.VARS[v]["id"], r["share_oracle"], r["share_sd"], r["vs_W9_pct"], r["r2_shape"], r["r2_shape_min"], r["sd_ratio_mean"],
                 r["sd_ratio_min"], r["level_err"], r["zero_months"]))
        if v == V1:
            bad += [] if r["share_oracle"] >= NZ_MIN and mv < m0 else ["A-NZ W15-WP1: доля %.3f < %.2f или не лучше W9" % (r["share_oracle"], NZ_MIN)]
    return bad


def het(D: dict, seeds, res: dict) -> list:
    bad, n = [], len(D["F0"])
    go, rv_ = np.log(PW.oracle_het(D) / D["F0"]), PW.rev(n)
    Dr, Dn, q, mo = ({V1: [], VC: []} for _ in range(4))
    qo, q0, wk = [], [], []
    for sd in seeds:
        Ds = KS.with_rv(D, PW.het(D, sd))
        dfs = {v: _run(Ds, v) for v in Dr}
        l0 = PW._loss(Ds["rv"], Ds["F0"])
        for v, df in dfs.items():
            _, fin, a = _cost(Ds, df)
            dd = PW._loss(Ds["rv"], df["F"].to_numpy()) - l0
            Dr[v].append(float(dd[a & rv_].mean()))
            Dn[v].append(float(dd[a & ~rv_].mean()))
            q[v].append(KS.qlike(Ds["rv"][a], df["F"].to_numpy()[a]))
            mo[v].append(_months(df))
            bad += [] if fin else ["%s: F не конечен или ≤ 0 (неоднородный, seed %d)" % (v, sd)]
        q0.append(KS.qlike(Ds["rv"][a], Ds["F0"][a]))
        qo.append(KS.qlike(Ds["rv"][a], (D["F0"] * np.exp(go))[a]))
        wk.append(PW.weak(Ds["rv"], dfs[V1]["F"].to_numpy(), dfs[VC]["F"].to_numpy(), Ds["F0"]))
    dc, dw = np.array(Dr[VC]), np.array(Dr[V1])
    tc = float(dc.mean() / (dc.std(ddof=1) / np.sqrt(len(dc)))) if len(dc) > 1 and dc.std(ddof=1) > 0 else (np.inf if dc.mean() > 0 else 0.0)
    share = float((dc.mean() - dw.mean()) / dc.mean()) if dc.mean() > 0 else np.nan
    m0, mor = float(np.mean(q0)), float(np.mean(qo))
    paths = {}
    for x in mo[V1]:
        for k, c in x["paths"].items():
            paths[k] = paths.get(k, 0) + c
    r = dict(D_rev_ctl=float(dc.mean()), D_rev_wp=float(dw.mean()), t_ctl=tc, share_rev=share, share_sd=float(np.std(1.0 - dw / dc, ddof=1)) if len(dc) > 1 else 0.0,
             D_nrm_ctl=float(np.mean(Dn[VC])), D_nrm_wp=float(np.mean(Dn[V1])), q_wp=float(np.mean(q[V1])), q_ctl=float(np.mean(q[VC])), q_W9=m0, q_orc=mor,
             price_abs=float(np.mean(q[V1]) - np.mean(q[VC])), price_pct=100.0 * (float(np.mean(q[V1])) / float(np.mean(q[VC])) - 1.0),
             share_orc_wp=(m0 - float(np.mean(q[V1]))) / (m0 - mor), share_orc_ctl=(m0 - float(np.mean(q[VC]))) / (m0 - mor),
             weak_wp=float(np.nanmean([x["weak"] for x in wk])), weak_ctl=float(np.nanmean([x["weak_ctrl"] for x in wk])), max_b_wp=float(np.mean([x["max_b"] for x in wk])),
             max_b_ctl=float(np.mean([x["max_b_ctrl"] for x in wk])), zero_months_wp=float(np.mean([x["zero"] for x in mo[V1]])), paths_wp=paths)
    res["het"] = r
    print("A-WP [неоднородный мир, %d реализ.]: D̄_rev γ = 0 %.5f (t %.1f; знаменатель > 0 и t ≥ %.0f), WP1 %.5f; доля снятого вреда %.3f (sd %.3f; порог %.2f)"
          % (len(seeds), r["D_rev_ctl"], tc, T_MIN, r["D_rev_wp"], share, r["share_sd"], WP_MIN))
    print("справочно [неоднородный]: цена средней точности q̄(WP1) − q̄(γ = 0) = %+.6f (%+.3f %%); необращённые блоки: D̄ WP1 %.5f, γ = 0 %.5f; доля оракула WP1 %.3f, γ = 0 %.3f; "
          "слабые по контролю: d WP1 %.5f, γ = 0 %.5f; max_b WP1 %.5f, γ = 0 %.5f; месяцев θ̂₁ = 0 у WP1 %.3f; пути %s"
          % (r["price_abs"], r["price_pct"], r["D_nrm_wp"], r["D_nrm_ctl"], r["share_orc_wp"], r["share_orc_ctl"], r["weak_wp"], r["weak_ctl"], r["max_b_wp"], r["max_b_ctl"],
             r["zero_months_wp"], paths))
    bad += [] if dc.mean() > 0 and tc >= T_MIN else ["A-WP: знаменатель D̄_rev(γ = 0) = %.5f, t %.1f — недостаточен" % (dc.mean(), tc)]
    bad += [] if np.isfinite(share) and share >= WP_MIN else ["A-WP W15-WP1: доля снятого вреда %.3f < %.2f" % (share, WP_MIN)]
    return bad


def syn(D: dict, cfg: dict) -> tuple:
    res = {}
    bad = null(D, cfg["null"], res) + eff(D, cfg["eff"], res) + het(D, cfg["het"], res)
    return bad, res
