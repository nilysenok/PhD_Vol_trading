"""Проверки S-AC-EVAL (E.G1, E.G2, A.G6): `problems(t, inp, rep, ckpt, tx)`, `problems_2x2(rep, ckpt)`, `known_answer_2x2()` — только чтение. Независимый пересчёт: QLIKE (`v4_ntp_state.qlike`), Δ, бутстрап (свежий `stat_idx`), Холм (своя реализация, N из ключа `S.AC.registered`,
не по числу строк и не максимум по `S.*.registered`, № 103/178; N − n_base = 4, N_wide − n_wide_base = 8; m = 13), DX-LVL (своя сборка), H-AC1…H-AC4, коды AC-DEC (разд. 8.4) и ответ «да» только при AC-DEC-1, фраза Ж-272 против `ac_spec_chk.phrase_ref`,
вердикты против Δ и p (№ 125/158/182 б), Σ вкладов лет = Δ (1e-12), доли дисперсии CHANGE = 1, окно D_M без обрезки, d / t_plus / rv всех рядов = `rck.parquet` побитно, порядок ключа `S.AC.eval` и таблиц (№ 30).
`known_answer_2x2`: известный ответ (i), (ii), (iii-о), (iii-н), I на синтетических рядах потерь + мутанты AC-M22 (перепутаны S-ACO / S-ACT, угол I по S-ACT вместо S-RCK, знак) и AC-M31 (N Холма = 13 строк) — каждый обязан быть пойман."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s11 import v4_ntp_state as NS
from models_v2.s16 import x1_w1_stat as SS
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import ac_eval_cfg as C
from models_v2.s18 import ac_eval_gd as GD
from models_v2.s18 import ac_eval_tab as T
from models_v2.s18.ac_eval_chk2 import holm_indep, known_answer_2x2, p_key, problems_2x2  # noqa: F401  (проверки ключа и 2 × 2 — в chk2)

SPEC = dict(ktrim=22, B=10000, block=20, seed=0, lag=8, m=13, thr=(0.415, 0.50, 1.00))
AC = "S-AC"


def q_indep(rv, F) -> float:
    return float(np.mean(NS.qlike(rv, F)))


def trim_indep(lh, lb, k: int = 22) -> float:
    d = np.asarray(lh, float) - np.asarray(lb, float)
    o = np.argsort(d, kind="stable")
    keep = np.setdiff1d(np.arange(len(d)), np.concatenate([o[:k], o[len(d) - k:]]))
    return 100.0 * float(d[keep].sum()) / float(np.asarray(lb, float)[keep].sum())


def lvl_indep(d, fa, ft) -> np.ndarray:
    r, mo, out = np.log(np.asarray(fa, float) / np.asarray(ft, float)), pd.DatetimeIndex(d).year * 100 + pd.DatetimeIndex(d).month, np.asarray(ft, float).copy()
    for k in np.unique(mo):
        out[mo == k] *= np.exp(r[mo == k].mean())
    return out


def p_const() -> list:
    ok = (C.KTRIM, C.M_FAMILY) == (SPEC["ktrim"], SPEC["m"]) and (S.B, S.MEAN_BLOCK, S.SEED) == (SPEC["B"], SPEC["block"], SPEC["seed"]) and S.nw_lag(C.N_D) == SPEC["lag"] and tuple(C.THR.values()) == SPEC["thr"]
    return [] if ok else ["константы спецификации изменены (K = 22, m = 13, B = 10 000, блок 20, seed 0, NW-8, 0,415 / 0,50 / 1,00)"]


def p_dates(inp: dict) -> list:
    rk, bad = inp["frames"]["S-RCK"], []
    for k, a in inp["frames"].items():
        ok = len(a) == C.N_D and (a["d"].to_numpy() == rk["d"].to_numpy()).all() and (pd.DatetimeIndex(a["t_plus"]) == pd.DatetimeIndex(rk["t_plus"])).all() and np.array_equal(a["rv"].to_numpy(), rk["rv"].to_numpy())
        bad += ["%s: d, t_plus, rv ≠ rck.parquet побитно" % k] * (not ok)
    return bad + ["N − n_base ≠ 4 или N_wide − n_wide_base ≠ 8 (разд. 8.1 спецификации)"] * (not (inp["N"] - inp["n_base"] == 4 and inp["N_wide"] - inp["n_wide_base"] == 8))


def p_qlike(t: dict, inp: dict) -> list:
    rv, F, tb, bad = inp["rv"], inp["F"], t["table"], []
    bad += ["n ≠ 2198 или границы дат"] * (not (len(rv) == C.N_D and (tb["n"] == C.N_D).all() and (tb["first_tplus"] == C.FIRST).all() and (tb["last_tplus"] == C.LAST).all()))
    bad += ["в первой таблице нет рядов или порядок ≠ заданию"] * (list(tb["series"]) != list(T.TABLE_ORDER))
    fr = inp["frames"]
    bad += ["DX-LVL ≠ независимому расчёту"] * (not np.allclose(F[C.LVL], lvl_indep(inp["d"], fr[AC]["F"], fr["S-ACT"]["F"]), rtol=1e-12, atol=0))
    for _, r in tb.iterrows():
        qs = q_indep(rv, F[r["series"]])
        bad += ["QLIKE %s ≠ независимому расчёту" % r["series"]] * (abs(r["qlike"] / qs - 1.0) > 1e-12)
        for b in C.FAM:
            bad += ["Δ %s к %s: знак или база" % (r["series"], b)] * (abs(r["d_%s_pct" % b] - 100.0 * (qs - q_indep(rv, F[b])) / q_indep(rv, F[b])) > 1e-9)
    return bad


def _ind_row(rv, F, h, b) -> tuple:
    """Независимые Δ (% базы) и бутстрап-интервал; база I — ряд ℓ_ACT + ℓ_ACO − ℓ_RCK, проценты — от Q(S-ACT)."""
    l = lambda k: NS.qlike(rv, F[k])  # noqa: E731
    lb = l("S-ACT") + l("S-ACO") - l("S-RCK") if b == T.I else l(b)
    base = float(l("S-ACT").mean()) if b == T.I else float(lb.mean())
    d = l(h) - lb
    return 100.0 * float(d.mean()) / base, d, base


def p_stats(t: dict, inp: dict) -> list:
    st, rv, F, bad = t["stats"], inp["rv"], inp["F"], []
    idx = S.stat_idx(C.N_D, SPEC["B"], SPEC["block"], SPEC["seed"])
    m = st[st["kind"] == "main"]
    bad += ["семейство Холма ≠ 13 строкам ADD разд. 4"] * (len(m) != SPEC["m"] or list(zip(m["series"], m["base"])) != list(T.ROWS))
    bad += ["N Холма ≠ ключу S.AC.registered (или N по числу строк, или = 13)"] * (not ((st["n_holm"] == inp["N"]).all() and (st["n_holm_wide"] == inp["N_wide"]).all() and inp["N"] > len(m) and inp["N_wide"] > inp["N"]))
    for col, N in (("p_holm_N", inp["N"]), ("p_holm_Nwide", inp["N_wide"]), ("p_holm_m", SPEC["m"])):
        bad += ["%s ≠ независимому Холму" % col] * (not np.allclose(m[col], holm_indep(m["p_dm"].to_numpy(), N), rtol=1e-12, atol=0))
    for _, r in st[st["window"] == "M"].iterrows():
        dl, d, base = _ind_row(rv, F, r["series"], r["base"])
        bad += ["Δ %s к %s: знак или база" % (r["series"], r["base"])] * (abs(r["delta_pct"] - dl) > 1e-9)
        bm = d[idx].mean(axis=1)
        lo, hi = 100 * np.percentile(bm, 5) / base, 100 * np.percentile(bm, 95) / base
        bad += ["интервал %s к %s ≠ независимому бутстрапу" % (r["series"], r["base"])] * (abs(lo - r["lo90"]) > 1e-9 or abs(hi - r["hi90"]) > 1e-9)
    for _, r in m.iterrows():
        need = T.need_spa(r["series"], r["base"])
        conf = bool(r["delta_pct"] < 0 and r["p_holm_N"] < 0.05 and (not need or r["p_spa_c"] < 0.05))
        bad += ["вердикт %s|%s: «подтверждено» ≠ правилу (№ 158)" % (r["series"], r["base"])] * (r["verdict"].startswith("лучше") != conf)
        bad += ["вердикт %s|%s: Δ ≥ 0 названо «лучше» (№ 125)" % (r["series"], r["base"])] * (r["delta_pct"] >= 0 and "численно не лучше" not in r["verdict"])
        bad += ["вердикт %s|%s: Δ < 0 назван «не лучше»" % (r["series"], r["base"])] * (r["delta_pct"] < 0 and "не лучше" in r["verdict"])
        bad += ["вердикт %s|%s: нет базы в тексте" % (r["series"], r["base"])] * (r["base"] not in r["verdict"])
    return bad


def _set_ok(rv, F, tp, b, lay) -> bool:
    yy, lz, lb = tp.year.to_numpy(), NS.qlike(rv, F[AC]), NS.qlike(rv, F[b])
    dl = lambda m: 100.0 * float(lz[m].mean() - lb[m].mean()) / float(lb[m].mean())  # noqa: E731
    mk = SS.period_masks(tp)
    c = SS.contrib(lz, lb, mk)
    best = min(c, key=c.get)
    loyo = 100.0 * float((lz[~mk[best]] - lb[~mk[best]]).sum()) / float(lb[~mk[best]].sum())
    return bool(dl(yy <= 2021) <= 0.415 and dl(yy >= 2022) <= 0.50 and dl(yy == 2018) <= 1.00 and loyo <= 0 and trim_indep(lz, lb) < 0 and trim_indep(NS.qlike(rv, F["X1_R(S-AC)"]), NS.qlike(rv, F[lay])) < 0)


def want_code(h: dict, lv: bool, conf1: bool) -> str:
    return "5" if not h["H-AC1"] else "4" if not h["H-AC2"] else "3" if not lv else "1" if conf1 else "2"


def p_dec(t: dict, inp: dict) -> list:
    from models_v2.s18 import ac_spec_chk as REF
    rv, F, tp, bad, d, st = inp["rv"], inp["F"], inp["tp"], [], t["dec"].set_index("id"), t["stats"]
    q = {k: q_indep(rv, F[k]) for k in list(C.SHOWN) + [C.LVL]}
    h = {k: q[AC] < q[b] for k, b in T.HYP.items()}
    dI = _ind_row(rv, F, AC, T.I)[0]
    h["H-AC3"], lv = dI < 0, q[AC] < q[C.LVL]
    for k in ("H-AC1", "H-AC2", "H-AC3", "H-AC4"):
        bad += ["%s ≠ независимому" % k] * (bool(d.loc[k, "passed"]) != bool(h[k]))
    bad += ["LVL ≠ независимому (DX-LVL)"] * (bool(d.loc["LVL", "passed"]) != bool(lv))
    for (name, b, lay) in GD.SETS:
        bad += ["набор %s: итог ≠ независимому" % name] * (bool(d.loc["У " + name, "passed"]) != _set_ok(rv, F, tp, b, lay))
    r = lambda hh, b: st[(st["kind"] == "main") & (st["hypothesis"] == "%s|%s" % (hh, b))].iloc[0]  # noqa: E731
    conf1 = bool(h["H-AC1"] and r(AC, "S-ACT")["p_holm_N"] < 0.05 and r(AC, "S-ACT")["p_spa_c"] < 0.05)
    want = want_code(h, lv, conf1)
    bad += ["AC-DEC %s ≠ независимому AC-DEC-%s" % (d.loc["AC-DEC", "value"], want)] * (str(d.loc["AC-DEC", "value"]) != "AC-DEC-" + want)
    bad += ["ответ Ж-271 «да» не при AC-DEC-1 (или не «да» при AC-DEC-1)"] * (str(d.loc["ответ Ж-271", "value"]) != ("да" if want == "1" else "численно да, не подтверждено" if want == "2" else "нет"))
    bad += ["текст AC-DEC без «Следующий шаг» или без оговорки о замене S-RCK"] * ("Следующий шаг: " not in str(d.loc["AC-DEC", "text"]) or "не заменяется без решения владельца" not in str(d.loc["AC-DEC", "text"]))
    ref = lambda hh, b, sp: (float(r(hh, b)["delta_pct"]), float(r(hh, b)["p_holm_N"])) + ((float(r(hh, b)["p_spa_c"]),) if sp else ())  # noqa: E731
    want_ph = REF.phrase_ref(ref("S-ACT", "S-RCK", False), ref(AC, "S-ACO", False), ref(AC, "S-ACT", True))
    bad += ["фраза Ж-272 ≠ ac_spec_chk.phrase_ref"] * (bool(d.loc["фраза Ж-272", "passed"]) != bool(want_ph) or (str(d.loc["фраза Ж-272", "text"]) == GD.PHRASE) != bool(want_ph))
    return bad + p_years(t, inp)


def p_years(t: dict, inp: dict) -> list:
    y, rv, F, tp, bad = t["years"], inp["rv"], inp["F"], inp["tp"], []
    bad += ["Σ вкладов %s ≠ Δ: %s к %s" % (kd, s, b) for (s, b, kd), gr in y[(y["base"] != "-") & y["kind"].isin(("period", "half"))].groupby(["series", "base", "kind"]) if abs(gr["contrib_pct"].sum() - gr["delta_total_pct"].iloc[0]) > 1e-12]
    lz, lb = NS.qlike(rv, F[AC]), NS.qlike(rv, F["S-ACT"])
    k = ~(tp == pd.Timestamp("2022-02-24"))
    got = float(y[(y["series"] == AC) & (y["base"] == "S-ACT") & (y["period"] == "no_day 2022-02-24")]["delta_pct"].iloc[0])
    bad += ["срез без 2022-02-24 ≠ независимому"] * (abs(got - 100.0 * float((lz - lb)[k].sum()) / float(lb[k].sum())) > 1e-9)
    c = t["change"].set_index(["item", "scope", "key"])["value"]
    bad += ["CHANGE: доли дисперсии уровня и остатка не складываются в 1"] * (abs(c[("split_lnF(AC/ACT)", "D_M", "share_sum_gap")]) > 1e-9)
    return bad + ["обрезка в основной Δ"] * (not (t["stats"][t["stats"]["kind"] == "main"]["n"] == C.N_D).all())


def problems(t: dict, inp: dict, rep, ckpt, tx: dict) -> list:
    return p_const() + p_dates(inp) + p_qlike(t, inp) + p_stats(t, inp) + p_dec(t, inp) + p_key(t, rep, ckpt, tx)
