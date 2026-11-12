"""Проверки S-T-EVAL (E.G1): `problems(t, inp, rep, ckpt, tx)` — только чтение. Независимый пересчёт: QLIKE (`v4_ntp_state.qlike` через `q_indep`), Δ, бутстрап (свежий `stat_idx`), Холм (своя реализация, N из СВОЕГО ключа `S.T.registered` и константы 868 / 3441, m = 7),
H-T1, H-T2, наборы А и Б (У1-S…У3-S, У5-S, У6-R), подтверждения и T-DEC, вклады лет (Σ = Δ, 1e-12), срез без 2022-02-24, окно D_M без обрезки, сохранённые S-RCK, S-RCD, S-RCKZ, S-RL1, W5-G, X1, K2, K3 против таблицы `S_RCD_TABLE.csv`,
разложение «замороженный π + реакция слоя» = Δ, отметка W.G6 (б), порядок ключа `S.T.eval` и таблиц."""
from __future__ import annotations

import datetime as dt
import hashlib
import json

import numpy as np
import pandas as pd

from models_v2.s16 import x1_w1_stat as SS
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import t_eval_cfg as C
from models_v2.s18 import t_eval_gd as GD
from models_v2.s18 import t_eval_par as PAR
from models_v2.s18.z_eval_chk import holm_indep, q_indep, trim_indep

SPEC = dict(ktrim=22, B=10000, block=20, seed=0, lag=8, n=868, nw=3441, m=7, thr=(0.415, 0.50, 1.00), win=1549)
T, TP, RCK = "S-RCKT", "S-RCKTp", "S-RCK"
MARK = "# исследовательский результат на раскрытой истории, не OOS; гипотеза выбрана после просмотра S-C, S-R, S-RCD, Б10"
SAVED = ("S-RCK", "S-RCD", "S-RCKZ", "S-RL1", "W5-G", "X1", "K2", "K3")


def p_const(inp: dict) -> list:
    ok = (C.KTRIM, C.N_HOLM, C.N_WIDE, C.M_FAMILY) == (SPEC["ktrim"], SPEC["n"], SPEC["nw"], SPEC["m"]) and (S.B, S.MEAN_BLOCK, S.SEED) == (SPEC["B"], SPEC["block"], SPEC["seed"]) and S.nw_lag(C.N_D) == SPEC["lag"]
    bad = [] if ok and tuple(C.THR.values()) == SPEC["thr"] else ["константы спецификации изменены (K = 22, N = 868 / 3441, m = 7, B = 10 000, блок 20, seed 0, NW-8, 0,415 / 0,50 / 1,00)"]
    cp = json.loads(C.CKPT.read_text(encoding="utf-8")).get("S.T.registered", {})
    return bad + ["N Холма ≠ ключу S.T.registered (класс № 178) или ≠ 868 / 3441"] * (not ((inp["N"], inp["N_wide"]) == (cp.get("n"), cp.get("n_wide")) == (SPEC["n"], SPEC["nw"])))


def p_qlike(t: dict, inp: dict) -> list:
    rv, F, tb, bad = inp["rv"], inp["F"], t["table"], []
    bad += ["n ≠ 2198 или границы дат"] * (not (len(rv) == C.N_D and (tb["n"] == C.N_D).all() and (tb["first_tplus"] == C.FIRST).all() and (tb["last_tplus"] == C.LAST).all()))
    bad += ["в первой таблице нет рядов или порядок ≠ заданию"] * (list(tb["series"][:len(C.SHOWN)]) != list(C.SHOWN))
    for _, r in tb.iterrows():
        qs = q_indep(rv, F[r["series"]])
        bad += ["QLIKE %s ≠ независимому расчёту" % r["series"]] * (abs(r["qlike"] / qs - 1.0) > 1e-12)
        for b in C.BASES:
            bad += ["Δ %s к %s: знак или база" % (r["series"], b)] * (abs(r["d_%s_pct" % b] - 100.0 * (qs - q_indep(rv, F[b])) / q_indep(rv, F[b])) > 1e-9)
    return bad


def p_saved(t: dict, rep) -> list:
    """Сохранённые ряды — QLIKE из таблицы прежнего этапа S_RCD_TABLE.csv (12 значащих знаков в CSV)."""
    d = pd.read_csv(rep / "S_RCD_TABLE.csv", comment="#").set_index("series")["qlike"]
    q = t["table"].set_index("series")["qlike"]
    return ["сохранённый %s: QLIKE не сходится с S_RCD_TABLE.csv" % k for k in SAVED if k not in d.index or not abs(q[k] / float(d[k]) - 1.0) <= 1e-10]


def p_stats(t: dict, inp: dict) -> list:
    st, rv, F, bad = t["stats"], inp["rv"], inp["F"], []
    idx = S.stat_idx(C.N_D, SPEC["B"], SPEC["block"], SPEC["seed"])
    m = st[st["kind"] == "main"]
    bad += ["семейство Холма ≠ 7 гипотезам S-RCKT"] * (len(m) != 7 or set(m["series"]) - {T, "X1_T(S-RCKT)"} != set())
    bad += ["N Холма ≠ 868 / 3441"] * (not ((st["n_holm"] == SPEC["n"]).all() and (st["n_holm_wide"] == SPEC["nw"]).all()))
    for col, N in (("p_holm_N", SPEC["n"]), ("p_holm_Nwide", SPEC["nw"]), ("p_holm_m", 7)):
        bad += ["%s ≠ независимому Холму" % col] * (not np.allclose(m[col], holm_indep(m["p_dm"].to_numpy(), N), rtol=1e-12, atol=0))
    for _, r in st[st["window"] == "M"].iterrows():
        qh, qb = q_indep(rv, F[r["series"]]), q_indep(rv, F[r["base"]])
        bad += ["Δ %s к %s: знак или база" % (r["series"], r["base"])] * (abs(r["delta_pct"] - 100.0 * (qh - qb) / qb) > 1e-9)
        ci = S.boot_ci(S.Q.ql(rv, F[r["series"]]), S.Q.ql(rv, F[r["base"]]), idx)
        bad += ["интервал %s к %s ≠ независимому бутстрапу" % (r["series"], r["base"])] * (abs(ci["lo90"] - r["lo90"]) > 1e-9 or abs(ci["hi90"] - r["hi90"]) > 1e-9)
    for _, r in m.iterrows():
        conf = bool(r["delta_pct"] < 0 and r["p_holm_N"] < 0.05 and r["p_spa_c"] < 0.05)
        bad += ["вердикт %s: «подтверждено» ≠ правилу (№ 158)" % r["hypothesis"]] * (r["verdict"].startswith("лучше") != conf)
        bad += ["вердикт %s: Δ ≥ 0 названо «лучше» (№ 125)" % r["hypothesis"]] * (r["delta_pct"] >= 0 and "численно не лучше" not in r["verdict"])
    a = st[st["kind"] == "active"]
    return bad + ["активное окно: n ≠ 1549 или даты"] * (not ((a["n"] == SPEC["win"]).all() and (a["first"] == "2020-08-04").all() and (a["last"] == C.LAST).all()))


def _set_ok(rv, F, tp, b, lay) -> bool:
    yy, lz, lb = tp.year.to_numpy(), S.Q.ql(rv, F[T]), S.Q.ql(rv, F[b])
    dl = lambda m: 100.0 * float(lz[m].mean() - lb[m].mean()) / float(lb[m].mean())
    mk = SS.period_masks(tp)
    c = SS.contrib(lz, lb, mk)
    best = min(c, key=c.get)
    loyo = 100.0 * float((lz[~mk[best]] - lb[~mk[best]]).sum()) / float(lb[~mk[best]].sum())
    return bool(dl(yy <= 2021) <= 0.415 and dl(yy >= 2022) <= 0.50 and dl(yy == 2018) <= 1.00 and loyo <= 0 and trim_indep(lz, lb) < 0 and trim_indep(S.Q.ql(rv, F["X1_T(S-RCKT)"]), S.Q.ql(rv, F[lay])) < 0)


def p_dec(t: dict, inp: dict) -> list:
    rv, F, tp, bad = inp["rv"], inp["F"], inp["tp"], []
    q = {k: q_indep(rv, F[k]) for k in (T, TP, RCK, "S-RCKTs", "S-RCKT0", "S-RCDT")}
    d, y, st = t["dec"].set_index("id"), t["years"], t["stats"]
    h1, h2, lt_s, lt_0 = q[T] < q[RCK], q[T] < q[TP], q[T] < q["S-RCKTs"], q[T] < q["S-RCKT0"]
    bad += ["H-T1 / H-T2 ≠ независимым (базы S-RCK и S-RCKTp)"] * (bool(d.loc["H-T1", "passed"]) != h1 or bool(d.loc["H-T2", "passed"]) != h2)
    bad += ["H-T1: Δ не в % QLIKE S-RCK"] * (abs(d.loc["H-T1", "value"] - 100.0 * (q[T] - q[RCK]) / q[RCK]) > 1e-9)
    bad += ["H-T2: Δ не в % QLIKE А1"] * (abs(d.loc["H-T2", "value"] - 100.0 * (q[T] - q[TP]) / q[TP]) > 1e-9)
    bad += ["строки «T против А1b / А2» ≠ независимым"] * (bool(d.loc["T против А1b", "passed"]) != lt_s or bool(d.loc["T против А2", "passed"]) != lt_0)
    oks = [_set_ok(rv, F, tp, b, lay) for _, b, lay in GD.SETS]
    for (name, *_), ok in zip(GD.SETS, oks):
        bad += ["набор %s: итог ≠ независимому" % name] * (bool(d.loc["У " + name, "passed"]) != ok)
    g = lambda b: st[(st["kind"] == "main") & (st["hypothesis"] == "%s|%s" % (T, b))].iloc[0]
    c1, c2 = bool(h1 and g(RCK)["p_holm_N"] < 0.05 and g(RCK)["p_spa_c"] < 0.05), bool(h2 and g(TP)["p_holm_N"] < 0.05 and g(TP)["p_spa_c"] < 0.05)
    want = "1" if h1 and h2 and lt_s and lt_0 and all(oks) else "2" if h1 and h2 else "3" if h1 else "4"
    bad += ["T-DEC %s ≠ независимому %s" % (d.loc["T-DEC", "value"], want)] * (str(d.loc["T-DEC", "value"]) != want)
    bad += ["подтверждения H-T1 / H-T2 ≠ независимым"] * (bool(d.loc["подтверждение H-T1", "passed"]) != c1 or bool(d.loc["подтверждение H-T2", "passed"]) != c2)
    bad += ["Δ(А3 к S-RCKT) или Δ(А2 к S-RCK) ≠ независимым"] * (abs(d.loc["Δ(А3 к S-RCKT)", "value"] - 100.0 * (q["S-RCDT"] - q[T]) / q[T]) > 1e-9 or abs(d.loc["Δ(А2 к S-RCK)", "value"] - 100.0 * (q["S-RCKT0"] - q[RCK]) / q[RCK]) > 1e-9)
    bad += ["нет отметки W.G6 (б) в DEC или PARAMS"] * (PAR.NOTE not in str(d.loc["T-DEC", "text"]) or PAR.NOTE != str(d.loc["отметка W.G6 (б)", "condition"]) or PAR.NOTE not in set(t["params"]["key"].astype(str)))
    bad += ["Σ вкладов %s ≠ Δ: %s к %s" % (kd, h, b) for (h, b, kd), gr in y[y["base"] != "-"].groupby(["series", "base", "kind"]) if abs(gr["contrib_pct"].sum() - gr["delta_total_pct"].iloc[0]) > 1e-12]
    return bad + ["T-DEC-1 без всех условий"] * (str(d.loc["T-DEC", "value"]) == "1" and not (h1 and h2 and lt_s and lt_0 and all(oks)))


def p_params(t: dict) -> list:
    p = t["params"]
    x = p[p["kind"].str.startswith("decomp_vs")].pivot_table(index="variant", columns="item", values="value")
    return ["разложение «π замороженный + реакция слоя» ≠ Δ: %s" % v for v, r in x.iterrows() if abs(r["frozen_pi"] + r["layer_reaction"] - r["total"]) > 1e-12]


def p_slices(t: dict, inp: dict) -> list:
    rv, F, tp, c, bad = inp["rv"], inp["F"], inp["tp"], t["conc"], []
    lz, lb = S.Q.ql(rv, F[T]), S.Q.ql(rv, F[RCK])
    k = ~(tp == pd.Timestamp("2022-02-24"))
    got = float(c[(c["series"] == T) & (c["base"] == RCK) & (c["item"] == "no_day")]["value"].iloc[0])
    bad += ["срез без 2022-02-24 ≠ независимому"] * (abs(got - 100.0 * float((lz - lb)[k].sum()) / float(lb[k].sum())) > 1e-9)
    return bad + ["обрезка в основной Δ"] * (not (t["stats"][t["stats"]["kind"] == "main"]["n"] == C.N_D).all())


def p_key(t: dict, rep, ckpt, tx: dict) -> list:
    cp = json.loads(ckpt.read_text(encoding="utf-8")) if ckpt.exists() else {}
    k, bad = cp.get(C.KEY), []
    if not k:
        return ["ключа S.T.eval нет"]
    pt = lambda s: dt.datetime.strptime(s, "%d.%m.%Y %H:%M:%S")
    bad += ["S.T.eval не позже регистрации S.T.registered"] * (not ("S.T.registered" in cp and pt(cp["S.T.registered"]["registered_at"]) < pt(k["written_at"])))
    first = min((dt.datetime.fromtimestamp((rep / n).stat().st_mtime) for n in tx if (rep / n).exists()), default=None)
    bad += ["ключ S.T.eval позже самой ранней таблицы"] * (first is not None and pt(k["written_at"]) > first.replace(microsecond=0) + dt.timedelta(seconds=1))
    bad += ["хэш таблицы %s ≠ ключу" % n for n, v in tx.items() if k["outputs"].get(n) != hashlib.sha256(v.encode("utf-8")).hexdigest()]
    return bad + ["первая строка таблицы не пометка"] * (not all(v.startswith(MARK) for v in tx.values()))


def problems(t: dict, inp: dict, rep, ckpt, tx: dict) -> list:
    return p_const(inp) + p_qlike(t, inp) + p_saved(t, rep) + p_stats(t, inp) + p_dec(t, inp) + p_params(t) + p_slices(t, inp) + p_key(t, rep, ckpt, tx)
