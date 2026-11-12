"""Проверки S-B10-EVAL-1 (E1.G1): `problems(t, inp, rep, ckpt, tx)` — только чтение. Независимый пересчёт: QLIKE (`v4_ntp_state.qlike`), Δ, бутстрап (свежий `stat_idx`), Холм (своя реализация, N из ключа и константы 863 / 3431, m = 10),
H-B10a/b/R, наборы А и Б (У1-S…У3-S, У5-S, У6-R), подтверждения, A-B10 и B10-DEC, Σ вкладов лет = Δ (1e-12), срез без 2022-02-24, окно D_M без обрезки, sha D_M у рядов Б10 / S-RCD / S-RCK,
сохранённые S-RCK, S-RCD, W5-G, X1 против `S_RCD_TABLE.csv` (абсолютно ≤ 1e-12), порядок ключа `S.B10.eval` и таблиц, нулевая синтетика."""
from __future__ import annotations

import datetime as dt
import hashlib
import json

import numpy as np
import pandas as pd

from models_v2.s16 import x1_w1_stat as SS
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import b10_eval_cfg as C
from models_v2.s18 import b10_eval_gd as GD
from models_v2.s18.z_eval_chk import holm_indep, q_indep, trim_indep

SPEC = dict(ktrim=22, B=10000, block=20, seed=0, lag=8, n=863, nw=3431, m=10, thr=(0.415, 0.50, 1.00), win=1549)
B, LB, SETS = "S-B10", "X1_B(S-B10)", (("к W5-G", "W5-G", "X1"), ("к S-RCK", "S-RCK", "X1_R(S-RCK)"))
SAVED = ("S-RCK", "S-RCD", "W5-G", "X1")


def p_const() -> list:
    ok = (C.KTRIM, C.N_HOLM, C.N_WIDE, C.M_FAMILY) == (SPEC["ktrim"], SPEC["n"], SPEC["nw"], SPEC["m"]) and (S.B, S.MEAN_BLOCK, S.SEED) == (SPEC["B"], SPEC["block"], SPEC["seed"]) and S.nw_lag(C.N_D) == SPEC["lag"]
    return [] if ok and tuple(C.THR.values()) == SPEC["thr"] else ["константы спецификации изменены (K = 22, N = 863 / 3431, m = 10, B = 10 000, блок 20, seed 0, NW-8, 0,415 / 0,50 / 1,00)"]


def p_dm(inp: dict) -> list:
    bad = ["sha d / t⁺ / RV ≠ разд. 9 у %s" % k for k in C.B10S + ("S-RCD", "S-RCK") if any(C.sha16(inp["frames"][k][c]) != v for c, v in C.WANT.items())]
    return bad + ["n ≠ 2198 или N ≠ ключу регистрации"] * (not (len(inp["rv"]) == C.N_D and (inp["N"], inp["N_wide"]) == (SPEC["n"], SPEC["nw"])))


def p_qlike(t: dict, inp: dict) -> list:
    rv, F, tb, bad = inp["rv"], inp["F"], t["table"], []
    bad += ["n ≠ 2198 или границы дат"] * (not ((tb["n"] == C.N_D).all() and (tb["first_tplus"] == C.FIRST).all() and (tb["last_tplus"] == C.LAST).all()))
    bad += ["в первой таблице нет рядов или порядок ≠ заданию"] * (list(tb["series"][:len(C.SHOWN)]) != list(C.SHOWN))
    for _, r in tb.iterrows():
        qs = q_indep(rv, F[r["series"]])
        bad += ["QLIKE %s ≠ независимому расчёту" % r["series"]] * (abs(r["qlike"] / qs - 1.0) > 1e-12)
        for b in C.BASES:
            bad += ["Δ %s к %s: знак или база" % (r["series"], b)] * (abs(r["d_%s_pct" % b] - 100.0 * (qs - q_indep(rv, F[b])) / q_indep(rv, F[b])) > 1e-9)
    return bad


def p_saved(t: dict, rep) -> list:
    """S-RCK, S-RCD, W5-G, X1 — QLIKE из `S_RCD_TABLE.csv` (12 значащих знаков в CSV; сверка абсолютная ≤ 1e-12, QLIKE < 1)."""
    d, q = pd.read_csv(rep / "S_RCD_TABLE.csv", comment="#").set_index("series")["qlike"], t["table"].set_index("series")["qlike"]
    return ["сохранённый %s: QLIKE не сходится с S_RCD_TABLE.csv" % k for k in SAVED if not abs(q[k] - float(d[k])) <= 1e-12]


def p_stats(t: dict, inp: dict) -> list:
    st, rv, F, bad = t["stats"], inp["rv"], inp["F"], []
    idx = S.stat_idx(C.N_D, SPEC["B"], SPEC["block"], SPEC["seed"])
    m = st[st["kind"] == "main"]
    want = {"%s|%s" % (B if h != "X1" else LB, h) for h in ("S-RCK", "S-B10P", "S-B10C", "S-B10S", "S-B10F", "S-RCD", "W5-G", "X1", "K2", "K3")}
    bad += ["семейство Холма ≠ 10 гипотезам S-B10"] * (len(m) != 10 or set(m["hypothesis"]) != want)
    bad += ["N Холма ≠ 863 / 3431 или N ≠ ключу регистрации"] * (not ((st["n_holm"] == SPEC["n"]).all() and (st["n_holm_wide"] == SPEC["nw"]).all()))
    for col, N in (("p_holm_N", SPEC["n"]), ("p_holm_Nwide", SPEC["nw"]), ("p_holm_m", 10)):
        bad += ["%s ≠ независимому Холму" % col] * (not np.allclose(m[col], holm_indep(m["p_dm"].to_numpy(), N), rtol=1e-12, atol=0))
    dd = st[st["kind"] == "decomp"]
    bad += ["Холм разложения ≠ независимому по своим 4 p"] * (len(dd) != 4 or not all(np.allclose(dd[c], holm_indep(dd["p_dm"].to_numpy(), n), rtol=1e-12) for c, n in (("p_holm_N", SPEC["n"]), ("p_holm_m", 4))))
    for _, r in st[st["window"] == "M"].iterrows():
        qh, qb = q_indep(rv, F[r["series"]]), q_indep(rv, F[r["base"]])
        bad += ["Δ %s к %s: знак или база" % (r["series"], r["base"])] * (abs(r["delta_pct"] - 100.0 * (qh - qb) / qb) > 1e-9)
        ci = S.boot_ci(S.Q.ql(rv, F[r["series"]]), S.Q.ql(rv, F[r["base"]]), idx)
        bad += ["интервал %s к %s ≠ независимому бутстрапу" % (r["series"], r["base"])] * (abs(ci["lo90"] - r["lo90"]) > 1e-9 or abs(ci["hi90"] - r["hi90"]) > 1e-9)
    for _, r in m.iterrows():
        conf = bool(r["delta_pct"] < 0 and r["p_holm_N"] < 0.05 and r["p_spa_c"] < 0.05)
        bad += ["вердикт %s: «подтверждено» ≠ правилу (№ 158)" % r["hypothesis"]] * (r["verdict"].startswith("лучше") != conf)
        bad += ["вердикт %s: Δ ≥ 0 названо «лучше» (№ 125)" % r["hypothesis"]] * (r["delta_pct"] >= 0 and "численно не лучше" not in r["verdict"])
        bad += ["вердикт %s: слово «эквивалент»" % r["hypothesis"]] * ("эквивалент" in r["verdict"])
    a = st[st["kind"] == "active"]
    bad += ["активное окно: n ≠ 1549 или даты"] * (not ((a["n"] == SPEC["win"]).all() and (a["first"] == "2020-08-04").all() and (a["last"] == C.LAST).all()))
    return bad + ["обрезка в основной Δ"] * (not (m["n"] == C.N_D).all())


def _set_ok(rv, F, tp, b, lay) -> bool:
    yy, lz, lb = tp.year.to_numpy(), S.Q.ql(rv, F[B]), S.Q.ql(rv, F[b])
    dl = lambda mk: 100.0 * float(lz[mk].mean() - lb[mk].mean()) / float(lb[mk].mean())
    mk = SS.period_masks(tp)
    c = SS.contrib(lz, lb, mk)
    best = min(c, key=c.get)
    loyo = 100.0 * float((lz[~mk[best]] - lb[~mk[best]]).sum()) / float(lb[~mk[best]].sum())
    return bool(dl(yy <= 2021) <= 0.415 and dl(yy >= 2022) <= 0.50 and dl(yy == 2018) <= 1.00 and loyo <= 0 and trim_indep(lz, lb) < 0 and trim_indep(S.Q.ql(rv, F[LB]), S.Q.ql(rv, F[lay])) < 0)


def _a_b10(q: dict, comp) -> str:
    if not (q[B] < q["S-RCK"] and q[B] < q["S-B10P"]):
        return "1"
    if q[B] >= q["S-B10C"]:
        return "2"
    if q[B] >= q["S-B10S"]:
        return "3"
    return "4-5" if comp is None else ("5" if comp == GD.COMP_OK else "4")


def p_dec(t: dict, inp: dict, rep) -> list:
    rv, F, tp, bad = inp["rv"], inp["F"], inp["tp"], []
    q = {k: q_indep(rv, F[k]) for k in ("S-B10", "S-B10P", "S-B10C", "S-B10S", "S-B10F", "S-RCK", "W5-G")}
    d, y, st = t["dec"].set_index("id"), t["years"], t["stats"]
    g = lambda b: st[(st["kind"] == "main") & (st["hypothesis"] == "%s|%s" % (B, b))].iloc[0]
    ha, hb = q[B] < q["S-RCK"], q[B] < q["S-B10P"]
    for k, b, h in (("H-B10a", "S-RCK", ha), ("H-B10b", "S-B10P", hb), ("H-B10R", "S-B10F", q[B] < q["S-B10F"])):
        bad += ["%s ≠ независимому (база должна быть %s)" % (k, b)] * (bool(d.loc[k, "passed"]) != bool(h))
        bad += ["%s: Δ не в %% QLIKE %s" % (k, b)] * (abs(d.loc[k, "value"] - 100.0 * (q[B] - q[b]) / q[b]) > 1e-9)
    bad += ["H-B10 ≠ H-B10a ∧ H-B10b"] * (bool(d.loc["H-B10", "passed"]) != bool(ha and hb))
    oks = [_set_ok(rv, F, tp, b, lay) for _, b, lay in SETS]
    for (name, *_), ok in zip(SETS, oks):
        bad += ["набор %s: итог ≠ независимому" % name] * (bool(d.loc["У " + name, "passed"]) != ok)
    ca = bool(ha and g("S-RCK")["p_holm_N"] < 0.05 and g("S-RCK")["p_spa_c"] < 0.05)
    cb = bool(hb and g("S-B10P")["p_holm_N"] < 0.05 and g("S-B10P")["p_spa_c"] < 0.05)
    bad += ["подтверждение H-B10a ≠ независимому (SPA (а))"] * (bool(d.loc["подтверждение H-B10a", "passed"]) != ca)
    bad += ["подтверждение H-B10b ≠ независимому (SPA (б))"] * (bool(d.loc["подтверждение H-B10b", "passed"]) != cb)
    comp = GD.read_comp(rep)
    bad += ["A-B10 %s ≠ независимому %s" % (d.loc["A-B10", "value"], _a_b10(q, comp))] * (str(d.loc["A-B10", "value"]) != _a_b10(q, comp))
    want = "1" if ha and hb and all(oks) and ca else "2" if ha and hb and oks[0] else "3" if ha and hb else "4" if ha or hb else "5"
    bad += ["B10-DEC %s ≠ независимому %s" % (d.loc["B10-DEC", "value"], want)] * (str(d.loc["B10-DEC", "value"]) != want)
    bad += ["«превзошёл» без подтверждения, без набора А или Б"] * (str(d.loc["B10-DEC", "value"]) == "1" and not (ca and all(oks)))
    bad += ["B10-DEC без A-B10, COMP или H-B10R в тексте"] * (not all(s in d.loc["B10-DEC", "text"] for s in ("A-B10", "COMP", "H-B10R")))
    bad += ["COMP отсутствует, а в DEC нет пометки «COMP — после EVAL-2»"] * (comp is None and "COMP — после EVAL-2" not in d.loc["B10-DEC", "text"])
    bad += ["Σ вкладов %s ≠ Δ: %s к %s" % (kd, h, b) for (h, b, kd), gr in y[y["base"] != "-"].groupby(["series", "base", "kind"]) if abs(gr["contrib_pct"].sum() - gr["delta_total_pct"].iloc[0]) > 1e-12]
    return bad + ["Σ вкладов лет ≠ Δ (identity_gap > 1e-12)"] * (t["identity"] > 1e-12)


def p_slices(t: dict, inp: dict) -> list:
    rv, F, tp, c = inp["rv"], inp["F"], inp["tp"], t["conc"]
    lz, lb = S.Q.ql(rv, F[B]), S.Q.ql(rv, F["S-RCK"])
    k = ~(tp == pd.Timestamp("2022-02-24"))
    got = float(c[(c["series"] == B) & (c["base"] == "S-RCK") & (c["item"] == "no_day")]["value"].iloc[0])
    return ["срез без 2022-02-24 ≠ независимому"] * (abs(got - 100.0 * float((lz - lb)[k].sum()) / float(lb[k].sum())) > 1e-9)


def _in_path(p: str, rep):
    return rep / p.rsplit("/", 1)[1] if p.startswith("docs/otchety/harj_struct/") else C.ROOT / p


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def p_key(t: dict, rep, ckpt, tx: dict) -> list:
    cp = json.loads(ckpt.read_text(encoding="utf-8")) if ckpt.exists() else {}
    k, bad = cp.get(C.KEY), []
    if not k:
        return ["ключа S.B10.eval нет"]
    pt = lambda s: dt.datetime.strptime(s, "%d.%m.%Y %H:%M:%S")
    bad += ["S.B10.eval не позже регистрации S.B10.registered"] * (not ("S.B10.registered" in cp and pt(cp["S.B10.registered"]["registered_at"]) < pt(k["written_at"])))
    first = min((dt.datetime.fromtimestamp((rep / n).stat().st_mtime) for n in tx if (rep / n).exists()), default=None)
    bad += ["ключ S.B10.eval позже самой ранней таблицы"] * (first is not None and pt(k["written_at"]) > first.replace(microsecond=0) + dt.timedelta(seconds=1))
    bad += ["хэш таблицы %s ≠ ключу" % n for n, v in tx.items() if k["outputs"].get(n) != hashlib.sha256(v.encode("utf-8")).hexdigest()]
    nul = rep / "S_B10_NULL.csv"
    bad += ["нет S_B10_NULL.csv или его sha ≠ ключу"] * (not nul.exists() or k["inputs"].get("docs/otchety/harj_struct/S_B10_NULL.csv") != hashlib.sha256(nul.read_bytes()).hexdigest())
    bad += ["ключ S.B10.eval раньше S_B10_NULL.csv"] * (nul.exists() and pt(k["written_at"]) < dt.datetime.fromtimestamp(nul.stat().st_mtime).replace(microsecond=0) - dt.timedelta(seconds=1))
    bad += ["хэш входа %s ≠ ключу (файл переписан после ключа без поля amended)" % p for p, v in k["inputs"].items() if _in_path(p, rep).exists() and _sha(_in_path(p, rep)) != v]    # дефект 2 S_B10_VERIFY: COMP.csv и прочие входы
    return bad + ["первая строка таблицы не пометка"] * (not all(v.startswith("# " + "исследовательский, на раскрытой истории, не OOS; гипотеза выбрана после просмотра S-R, S-L, S-Z, S-RCD; история раскрыта, не независимая проверка") for v in tx.values()))


def problems(t: dict, inp: dict, rep, ckpt, tx: dict) -> list:
    return p_const() + p_dm(inp) + p_qlike(t, inp) + p_saved(t, rep) + p_stats(t, inp) + p_dec(t, inp, rep) + p_slices(t, inp) + p_key(t, rep, ckpt, tx)
