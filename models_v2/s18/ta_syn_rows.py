"""S-TA-SYN: строки `S_TA_SYN.csv` (key, value, status) из повторов и части допуска (а)–(в) (`S_TA_SPEC.md` разд. 5.1, 5.3).
Δe(X − Y) = 100·[ē(X) − ē(Y)]/Q_or, Q_or — среднее ℓ(Z, 1) по R повторам; с. о. — по повторам, 90 % интервал среднего = среднее ± 1,645·sd/√R.
Доли — на повтор, затем среднее (повторы с разрывом ≤ 0 в среднее не входят: для «нулевого» g_1 = 0 — доля не определена, nan).
Реализованная QLIKE (часть (е)): Δ(X − Y) = 100·[Q(X)/Q(Y) − 1], доля [Q(X1) − Q(TA)]/g."""
from __future__ import annotations

import numpy as np

from models_v2.s18 import ta_syn as S

STAT = ("mean", "sd", "lo", "hi")
ADM_KEYS = ("S.speed.share_1.mean", "S.speed.share_C.mean", "S.speed.de.TA_TAP.mean", "S.mean.de.TA_TAC.mean", "S.mean.de.TAX_TA1.mean",
            "S.zero.de.TA_TA1.mean", "S.zero.de.TAC_TA1.mean", "S.zero.de.TAX_TA1.mean", "S.zero.de.TAP_TA1.mean")


def stats(x) -> tuple:
    """(среднее, с. о., нижняя и верхняя границы 90 % интервала среднего); nan-повторы отбрасываются."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return (float("nan"),) * 4
    m, sd = float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else float("nan")
    h = 1.645 * sd / np.sqrt(len(x))
    return m, sd, m - h, m + h


def share(num, g) -> np.ndarray:
    g = np.asarray(g, float)
    return np.where(g > 0, np.asarray(num, float) / np.where(g > 0, g, 1.0), np.nan)


def scenario(name: str, reps: list, qor: float, st: str) -> list:
    """Строки сценария name; st — статус ((г) для реальных экспертов)."""
    sd = st
    col = lambda f: np.array([f(r) for r in reps], float)               # noqa: E731
    E = {k: col(lambda r, k=k: r["e"][k]) for k in S.SERIES}
    Q = {k: col(lambda r, k=k: r["Q"][k]) for k in S.SERIES}
    g1, gC = col(lambda r: r["g1"]), col(lambda r: r["gC"])
    p, rows = "S.%s." % name, []
    rows += [(p + "g_1_pct.%s" % s_, v, st) for s_, v in zip(STAT, stats(100 * g1 / qor))] + [(p + "g_C_pct.%s" % s_, v, st) for s_, v in zip(STAT, stats(100 * gC / qor))]
    rows += [(p + "e_pct.%s.mean" % k, 100 * float(E[k].mean()) / qor, st) for k in S.SERIES]
    for nm, g in (("share_1", g1), ("share_C", gC)):
        base = E["TA1"] if nm == "share_1" else E["TAC"]
        rows += [(p + nm + "." + s_, v, sd) for s_, v in zip(STAT, stats(share(base - E["TA"], g)))]
    for x, y in S.PAIRS:
        rows += [(p + "de.%s_%s.%s" % (x, y, s_), v, sd) for s_, v in zip(STAT, stats(100 * (E[x] - E[y]) / qor))]
    for nm, g, base in (("share_1", g1, "TA1"), ("share_C", gC, "TAC")):
        rows += [(p + "Q_" + nm + "." + s_, v, "диагностика (е)") for s_, v in zip(STAT, stats(share(Q[base] - Q["TA"], g)))]
    for x, y in S.PAIRS:
        rows += [(p + "dQ_pct.%s_%s.%s" % (x, y, s_), v, "диагностика (е)") for s_, v in zip(STAT, stats(100 * (Q[x] / Q[y] - 1.0)))]
    for k in ("TA1", "TA", "TAC", "TAP"):
        for i, stn in enumerate(("N", "E")):
            rows += [(p + "sel.%s.%s.a%g" % (k, stn, g), float(np.mean([r["sel"][k][i][j] for r in reps])), "диагностика (д)") for j, g in enumerate((0.01, 0.02, 0.05))]
        rows.append((p + "sel.%s.alpha_eff" % k, float(np.mean([r["aeff"][k] for r in reps])), "диагностика (д)"))
    rows.append((p + "sel.TAX.b_nonzero_months", float(np.mean([r["bnz"] for r in reps])), "диагностика (д)"))
    return [(k, v, "допуск" if k in ADM_KEYS else ("диагностика" if s_ == "допуск" else s_)) for k, v, s_ in rows]


def build(pl: dict, runs: dict) -> list:
    qor = pl["Q_or"]
    rows = [("A.Q_or", qor, "допуск"), ("A.R", float(len(runs["speed"])), "допуск"), ("A.k", float(pl["k"]), "допуск"), ("A.k_bound", float(pl["k_bound"]), "допуск")]
    rows += [("A.g_1_pct.k%d" % k, 100 * g / qor, "допуск") for k, g in pl["g_1"].items()] + [("A.g_C_pct.k%d" % k, 100 * g / qor, "допуск") for k, g in pl["g_C"].items()]
    for name in ("speed", "zero", "mean"):
        rows += scenario(name, runs[name], qor, "допуск" if name in ("speed", "zero", "mean") else "диагностика")
    rows += scenario("real_speed", runs["real_speed"], qor, "диагностика (г)") + scenario("real_zero", runs["real_zero"], qor, "диагностика (г)")
    v = {a: b for a, b, _ in rows}
    a = admission(v)
    return rows + [("A.adm_a", float(a["a"]), "допуск"), ("A.adm_b", float(a["b"]), "допуск"), ("A.adm_c", float(a["c"]), "допуск"), ("A.admitted", float(a["admitted"]), "допуск")]


def admission(v: dict) -> dict:
    """Части (а), (б), (в) по средним; пороги — литералы спецификации (`ta_syn.SHARE_MIN`, `NULL_MIN`)."""
    sh1, shc, d_tap = v["S.speed.share_1.mean"], v["S.speed.share_C.mean"], v["S.speed.de.TA_TAP.mean"]
    pa = bool(sh1 >= S.SHARE_MIN and shc >= S.SHARE_MIN and d_tap < 0)
    pb = bool(v["S.mean.de.TA_TAC.mean"] >= S.NULL_MIN and v["S.mean.de.TAX_TA1.mean"] >= S.NULL_MIN)
    zero = {x: v["S.zero.de.%s_TA1.mean" % x] for x in ("TA", "TAC", "TAX", "TAP")}
    pc = bool(min(zero.values()) >= S.NULL_MIN)
    return dict(a=pa, b=pb, c=pc, admitted=bool(pa and pb and pc), a_vals=dict(share_1=sh1, share_C=shc, de_TA_TAP=d_tap),
                b_vals={"de_TA_TAC": v["S.mean.de.TA_TAC.mean"], "de_TAX_TA1": v["S.mean.de.TAX_TA1.mean"]}, c_vals=zero, share_min=S.SHARE_MIN, null_min_pct=S.NULL_MIN)
