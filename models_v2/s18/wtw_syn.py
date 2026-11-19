"""W15-TW, синтетика условий допуска (карточка `docs/otchety/harj_struct/W15/TW/CARD.md`, разд. 7, 8). Вызывается из `wtw_chk`.
Синтетика — только над W9: реальные календарь, W9-U1n (F0), признак D/RV склада DR; RV_syn = W9·exp(g − σ₀²/2 + σ₀ξ); реальная RV t⁺ — NaN (`wtw_walk.syn_frame`).
- `syn(cfg, D)`: нулевой мир (A-B8 по первым 5, A-B8w по всем); мир сдвига коэффициента (A-NZ, A-SH, A-WIN); стационарный мир и мир смены знака — справочно.
  Ряды на одних реализациях: TW1 = ½F_s + ½F_l (процедура допуска), TWs = F_s, long = F_l (= процедура DRr, главный контроль).
  База — W9; оракул — W9·e^{g}; знаменатель q̄_W9 − q̄_orc — средние по реализациям мира (№ 198); доля = (q̄_W9 − q̄)/(q̄_W9 − q̄_orc); порог 0,40.
API: `B8_MAX`, `NZ_MIN`, `SH_MIN`, `SD_MIN`, `N_B8`, `SER`; `run_all(D, pool, th_of, k_s)`; `syn(cfg, D) -> (bad, res)`."""
from __future__ import annotations

import numpy as np

from models_v2.s18 import wk_syn as KS
from models_v2.s18 import wtw_walk as BW

B8_MAX, NZ_MIN, SH_MIN, SD_MIN, N_B8 = 0.50, 0.40, 0.50, 0.25, 5
SER = ("TW1", "TWs", "long")
NAME = {"TW1": "W15-TW1", "TWs": "W15-TWs", "long": "длинное окно (= процедура W15-DRr)"}


def run_all(D: dict, pool=None, th_of=None, k_s=None) -> dict:
    ps, pl = BW.both(D, pool, th_of, k_s)
    return BW.outputs(D, ps, pl)


def _q(D: dict, F: np.ndarray, a: np.ndarray) -> float:
    return KS.qlike(D["rv"][a], F[a])


def _fin(o: dict) -> bool:
    return all(bool(np.isfinite(o[s]).all() and (o[s] > 0).all()) for s in SER)


def _null(cfg: dict, D: dict, res: dict) -> list:
    bad, cost = [], {s: [] for s in SER}
    for sd in cfg["null"]:
        Ds = KS.with_rv(D, KS.null(D, sd))
        o = run_all(Ds)
        a = o["act"]
        q0 = _q(Ds, Ds["F0"], a)
        for s in SER:
            cost[s].append(100.0 * (_q(Ds, o[s], a) / q0 - 1.0))
        bad += [] if _fin(o) else ["F не конечен или ≤ 0 (нуль, seed %d)" % sd]
    for s, c in cost.items():
        c = np.array(c)
        nb = min(N_B8, len(c))
        g = c[: len(c) // nb * nb].reshape(-1, nb).mean(1)
        r = dict(b8=float(c[:nb].mean()), b8_seeds=list(cfg["null"][:nb]), mean_all=float(c.mean()), n_all=len(c), sd=float(c.std(ddof=1)) if len(c) > 1 else 0.0,
                 groups_over=int((g > B8_MAX).sum()), groups=len(g), group_min=float(g.min()), group_max=float(g.max()), per_seed=[round(float(x), 6) for x in c])
        res["null_" + s] = r
        cond = s == "TW1"
        print("%s %s: B8 (seeds %d…%d) = %.3f %% (≤ %.2f); среднее по %d = %.3f %%; sd %.3f; групп по 5 с B8 > %.2f — %d из %d [min %.3f; max %.3f]"
              % ("A-B8/A-B8w" if cond else "справочно", NAME[s], cfg["null"][0], cfg["null"][nb - 1], r["b8"], B8_MAX, r["n_all"], r["mean_all"], r["sd"], B8_MAX,
                 r["groups_over"], r["groups"], r["group_min"], r["group_max"]))
        if cond:
            bad += [] if r["b8"] <= B8_MAX else ["A-B8 W15-TW1: %.3f %% > %.2f %%" % (r["b8"], B8_MAX)]
            bad += [] if r["mean_all"] <= B8_MAX else ["A-B8w W15-TW1: %.3f %% > %.2f %%" % (r["mean_all"], B8_MAX)]
    return bad


def _world(cfg: dict, D: dict, wn: str, kind: str, res: dict) -> list:
    """Мир kind: база W9, оракул W9·e^{g} (над поправкой слоёв нет — истина = неподвижная точка пути выпуска), знаменатель по миру, доля и порог — до запуска."""
    bad = []
    go = np.log(BW.oracle(D, kind) / D["F0"])
    q, sh, sdr, lev = ({s: [] for s in SER} for _ in range(4))
    q0, qo = [], []
    for sd in cfg[wn]:
        Ds = KS.with_rv(D, BW.eff(D, sd, kind))
        o = run_all(Ds)
        a = o["act"]
        for s in SER:
            la, g = np.log(o[s][a] / Ds["F0"][a]), go[a]
            q[s].append(_q(Ds, o[s], a))
            sh[s].append(1.0 - float(np.var(la - g)) / float(np.var(g)))
            sdr[s].append(float(np.std(la)) / float(np.std(g)))
            lev[s].append(float(np.mean(la - g)))
        bad += [] if _fin(o) else ["F не конечен или ≤ 0 (%s, seed %d)" % (wn, sd)]
        q0.append(_q(Ds, Ds["F0"], a))
        qo.append(_q(Ds, D["F0"] * np.exp(go), a))
    m0, mo = float(np.mean(q0)), float(np.mean(qo))
    for s in SER:
        mv = float(np.mean(q[s]))
        r = dict(seeds=[cfg[wn][0], cfg[wn][-1]], kind=kind, q_W9=m0, q_orc=mo, q=mv, share_oracle=(m0 - mv) / (m0 - mo),
                 share_sd=float(np.std([(a0 - x) / (m0 - mo) for a0, x in zip(q0, q[s])], ddof=1)) if len(q0) > 1 else 0.0,
                 r2_shape=float(np.mean(sh[s])), r2_shape_min=float(np.min(sh[s])), sd_ratio_mean=float(np.mean(sdr[s])), sd_ratio_min=float(np.min(sdr[s])),
                 level_err=float(np.mean(lev[s])), vs_W9_pct=100 * (mv / m0 - 1), denom_pct=100 * (m0 - mo) / m0)
        res["%s_%s" % (wn, s)] = r
        cond = wn == "eff" and s == "TW1"
        print("%s [мир %s, %d реализ.] %s: доля оракула %.3f (sd %.3f); R²_shape %.3f (min %.3f); sd(ln A)/sd(g) %.3f (min %.3f); ошибка уровня %+.4f; к W9 %.3f %%; знаменатель %.3f %%"
              % ("A-NZ/A-SH" if cond else "справочно", kind, len(cfg[wn]), NAME[s], r["share_oracle"], r["share_sd"], r["r2_shape"], r["r2_shape_min"], r["sd_ratio_mean"],
                 r["sd_ratio_min"], r["level_err"], r["vs_W9_pct"], r["denom_pct"]))
        if cond:
            bad += [] if r["share_oracle"] >= NZ_MIN and mv < m0 else ["A-NZ W15-TW1: доля %.3f < %.2f или не лучше W9" % (r["share_oracle"], NZ_MIN)]
            bad += [] if r["r2_shape"] >= SH_MIN and r["sd_ratio_min"] >= SD_MIN else ["A-SH W15-TW1: R²_shape %.3f < %.2f или min sd-доля %.3f < %.2f" % (r["r2_shape"], SH_MIN, r["sd_ratio_min"], SD_MIN)]
    d = np.array(q["TW1"]) - np.array(q["long"])       # парная разность потерь TW1 − длинное окно по реализациям (отрицательно — TW1 лучше)
    w = dict(mean_dq=float(d.mean()), sd_dq=float(d.std(ddof=1)) if len(d) > 1 else 0.0, n_better=int((d < 0).sum()), n=len(d),
             dshare=float(-d.mean() / (m0 - mo)), q_TW1=float(np.mean(q["TW1"])), q_long=float(np.mean(q["long"])))
    res["%s_win" % wn] = w
    cond = wn == "eff"
    print("%s [мир %s] TW1 − длинное окно (DRr): Δq̄ = %+.6f (sd по реализациям %.6f), TW1 лучше в %d из %d; разность долей %+.3f"
          % ("A-WIN" if cond else "справочно", kind, w["mean_dq"], w["sd_dq"], w["n_better"], w["n"], w["dshare"]))
    if cond:
        bad += [] if w["q_TW1"] < w["q_long"] else ["A-WIN: q̄(TW1) %.6f ≥ q̄(длинное окно) %.6f — смена окна не дала эффекта" % (w["q_TW1"], w["q_long"])]
    return bad


def syn(cfg: dict, D: dict) -> tuple:
    res = {}
    bad = _null(cfg, D, res) + _world(cfg, D, "eff", "shift", res) + _world(cfg, D, "stat", "stat", res) + _world(cfg, D, "flip", "flip", res)
    return bad, res
