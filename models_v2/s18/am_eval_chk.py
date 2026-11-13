"""Проверки S-AM-EVAL (E.G1): `problems(t, inp, rep, ckpt, tx)` — только чтение. Независимый пересчёт: QLIKE (`v4_ntp_state.qlike`), Δ, бутстрап (свежий `stat_idx`), Холм (своя реализация, N из ключа `S.AM.registered`, не по числу строк и не максимум по `S.*.registered`, № 103/178; N − n_base = 4, N_wide − n_wide_base = 8),
H-AM1…H-AM4, DX-LVL (своя группировка по месяцу), наборы А и Б (У1-S…У3-S, У5-S, У6-R у F и слоя X1_R), подтверждения, AM-DEC (разд. 6.6) и ответ «да» только при AM-DEC-1, правило формулировок (вердикт против Δ и p, № 125/158/182 б), вклады лет Σ = Δ (1e-12), срез без 2022-02-24,
распределение изменений (CHANGE: с. о., доля |·| > 1 %, доли дисперсии складываются в 1), окно D_M без обрезки, d / t_plus / rv всех рядов = `rck.parquet` побитно, порядок ключа `S.AM.eval` и таблиц (№ 30)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json

import numpy as np
import pandas as pd

from models_v2.s11 import v4_ntp_state as NS
from models_v2.s16 import x1_w1_stat as SS
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import am_eval_cfg as C
from models_v2.s18 import am_eval_gd as GD
from models_v2.s18 import am_eval_tab as T
from models_v2.s18.z_eval_chk import holm_indep, trim_indep

SPEC = dict(ktrim=22, B=10000, block=20, seed=0, lag=8, m=10, thr=(0.415, 0.50, 1.00), win=1549)
AM = "S-AM"
MARK = "# исследовательский результат на изученной истории, не независимое подтверждение; конструкция предложена после просмотра S-C, S-R, S-RCD, Б10, N1.6, N3.4, N3.6, IV, Г1"


def q_indep(rv, F) -> float:
    return float(np.mean(NS.qlike(rv, F)))


def lvl_indep(d, Fa, Fr) -> np.ndarray:
    r, d = np.log(Fa / Fr), pd.DatetimeIndex(d)
    mo, out = d.year * 100 + d.month, np.array(Fr, float)
    for k in np.unique(mo):
        m = mo == k
        out[m] = Fr[m] * np.exp(r[m].mean())
    return out


def p_const() -> list:
    ok = (C.KTRIM, C.M_FAMILY) == (SPEC["ktrim"], SPEC["m"]) and (S.B, S.MEAN_BLOCK, S.SEED) == (SPEC["B"], SPEC["block"], SPEC["seed"]) and S.nw_lag(C.N_D) == SPEC["lag"]
    return [] if ok and tuple(C.THR.values()) == SPEC["thr"] else ["константы спецификации изменены (K = 22, m = 10, B = 10 000, блок 20, seed 0, NW-8, 0,415 / 0,50 / 1,00)"]


def p_dates(inp: dict) -> list:
    rk, bad = inp["frames"]["S-RCK"], []
    for k, a in inp["frames"].items():
        ok = len(a) == C.N_D and (a["d"].to_numpy() == rk["d"].to_numpy()).all() and (pd.DatetimeIndex(a["t_plus"]) == pd.DatetimeIndex(rk["t_plus"])).all() and np.array_equal(a["rv"].to_numpy(), rk["rv"].to_numpy())
        bad += ["%s: d, t_plus, rv ≠ rck.parquet побитно" % k] * (not ok)
    return bad + ["N − n_base ≠ 4 или N_wide − n_wide_base ≠ 8 (разд. 9 спецификации)"] * (not (inp["N"] - inp["n_base"] == 4 and inp["N_wide"] - inp["n_wide_base"] == 8))


def p_qlike(t: dict, inp: dict) -> list:
    rv, F, tb, bad = inp["rv"], inp["F"], t["table"], []
    bad += ["n ≠ 2198 или границы дат"] * (not (len(rv) == C.N_D and (tb["n"] == C.N_D).all() and (tb["first_tplus"] == C.FIRST).all() and (tb["last_tplus"] == C.LAST).all()))
    bad += ["в первой таблице нет рядов или порядок ≠ заданию"] * (list(tb["series"]) != list(T.TABLE_ORDER))
    bad += ["ряд %s: длина ≠ 2198" % k for k, v in F.items() if len(v) != C.N_D]
    bad += ["DX-LVL ≠ независимому расчёту"] * (not np.allclose(F[C.LVL], lvl_indep(inp["d"], F["S-AM"], F["S-RCK"]), rtol=1e-12, atol=0))
    for _, r in tb.iterrows():
        qs = q_indep(rv, F[r["series"]])
        bad += ["QLIKE %s ≠ независимому расчёту" % r["series"]] * (abs(r["qlike"] / qs - 1.0) > 1e-12)
        for b in C.FAM:
            bad += ["Δ %s к %s: знак или база" % (r["series"], b)] * (abs(r["d_%s_pct" % b] - 100.0 * (qs - q_indep(rv, F[b])) / q_indep(rv, F[b])) > 1e-9)
    return bad


def p_stats(t: dict, inp: dict) -> list:
    st, rv, F, bad = t["stats"], inp["rv"], inp["F"], []
    idx = S.stat_idx(C.N_D, SPEC["B"], SPEC["block"], SPEC["seed"])
    m = st[st["kind"] == "main"]
    bad += ["семейство Холма ≠ 10 гипотезам S-AM"] * (len(m) != SPEC["m"] or list(m["base"]) != list(C.FAM) or set(m["series"]) != {AM})
    bad += ["N Холма ≠ ключу S.AM.registered (или N по числу строк)"] * (not ((st["n_holm"] == inp["N"]).all() and (st["n_holm_wide"] == inp["N_wide"]).all() and inp["N"] > len(m) and inp["N_wide"] > inp["N"]))
    for col, N in (("p_holm_N", inp["N"]), ("p_holm_Nwide", inp["N_wide"]), ("p_holm_m", SPEC["m"])):
        bad += ["%s ≠ независимому Холму" % col] * (not np.allclose(m[col], holm_indep(m["p_dm"].to_numpy(), N), rtol=1e-12, atol=0))
    for _, r in st[st["window"] == "M"].iterrows():
        qh, qb = q_indep(rv, F[r["series"]]), q_indep(rv, F[r["base"]])
        bad += ["Δ %s к %s: знак или база" % (r["series"], r["base"])] * (abs(r["delta_pct"] - 100.0 * (qh - qb) / qb) > 1e-9)
        ci = S.boot_ci(NS.qlike(rv, F[r["series"]]), NS.qlike(rv, F[r["base"]]), idx)
        bad += ["интервал %s к %s ≠ независимому бутстрапу" % (r["series"], r["base"])] * (abs(ci["lo90"] - r["lo90"]) > 1e-9 or abs(ci["hi90"] - r["hi90"]) > 1e-9)
    for _, r in m.iterrows():
        conf = bool(r["delta_pct"] < 0 and r["p_holm_N"] < 0.05 and r["p_spa_c"] < 0.05)
        bad += ["вердикт %s: «подтверждено» ≠ правилу (№ 158)" % r["hypothesis"]] * (r["verdict"].startswith("лучше") != conf)
        bad += ["вердикт %s: Δ ≥ 0 названо «лучше» (№ 125)" % r["hypothesis"]] * (r["delta_pct"] >= 0 and "численно не лучше" not in r["verdict"])
        bad += ["вердикт %s: Δ < 0 назван «не лучше»" % r["hypothesis"]] * (r["delta_pct"] < 0 and "не лучше" in r["verdict"])
        bad += ["вердикт %s: нет базы в тексте" % r["hypothesis"]] * (r["base"] not in r["verdict"])
    a = st[st["kind"] == "active"]
    return bad + ["активное окно: n ≠ 1549 или даты"] * (not ((a["n"] == SPEC["win"]).all() and (a["first"] == "2020-08-04").all() and (a["last"] == C.LAST).all()))


def _set_ok(rv, F, tp, b, lay) -> bool:
    yy, lz, lb = tp.year.to_numpy(), NS.qlike(rv, F[AM]), NS.qlike(rv, F[b])
    dl = lambda m: 100.0 * float(lz[m].mean() - lb[m].mean()) / float(lb[m].mean())
    mk = SS.period_masks(tp)
    c = SS.contrib(lz, lb, mk)
    best = min(c, key=c.get)
    loyo = 100.0 * float((lz[~mk[best]] - lb[~mk[best]]).sum()) / float(lb[~mk[best]].sum())
    t2 = trim_indep(NS.qlike(rv, F["X1_R(S-AM)"]), NS.qlike(rv, F[lay]))
    return bool(dl(yy <= 2021) <= 0.415 and dl(yy >= 2022) <= 0.50 and dl(yy == 2018) <= 1.00 and loyo <= 0 and trim_indep(lz, lb) < 0 and t2 < 0)


def p_dec(t: dict, inp: dict) -> list:
    rv, F, tp, bad = inp["rv"], inp["F"], inp["tp"], []
    q = {k: q_indep(rv, F[k]) for k in list(C.SHOWN) + [C.LVL]}
    d, st = t["dec"].set_index("id"), t["stats"]
    h = {k: q[AM] < q[b] for k, b in T.HYP.items()}
    lv = q[AM] < q[C.LVL]
    for k, b in T.HYP.items():
        bad += ["%s ≠ независимому (база %s)" % (k, b)] * (bool(d.loc[k, "passed"]) != bool(h[k]))
        bad += ["%s: Δ не в %% QLIKE базы" % k] * (abs(d.loc[k, "value"] - 100.0 * (q[AM] - q[b]) / q[b]) > 1e-9)
    bad += ["LVL ≠ независимому (DX-LVL)"] * (bool(d.loc["LVL", "passed"]) != bool(lv))
    oks = [_set_ok(rv, F, tp, b, lay) for _, b, lay in GD.SETS]
    for (name, *_), ok in zip(GD.SETS, oks):
        bad += ["набор %s: итог ≠ независимому" % name] * (bool(d.loc["У " + name, "passed"]) != ok)
    conf = {}
    for k, b in T.HYP.items():
        r = st[(st["kind"] == "main") & (st["hypothesis"] == "%s|%s" % (AM, b))].iloc[0]
        conf[k] = bool(h[k] and r["p_holm_N"] < 0.05 and r["p_spa_c"] < 0.05)
        bad += ["подтверждение %s ≠ независимому" % k] * (bool(d.loc["подтверждение " + k, "passed"]) != conf[k])
    want = "5" if not h["H-AM1"] else "3" if not (h["H-AM2"] and h["H-AM3"] and lv) else "4" if not h["H-AM4"] else "1" if all(oks) else "2"
    bad += ["AM-DEC %s ≠ независимому AM-DEC-%s" % (d.loc["AM-DEC", "value"], want)] * (str(d.loc["AM-DEC", "value"]) != "AM-DEC-" + want)
    bad += ["ответ Ж-268 «да» не при AM-DEC-1 (или «нет» при AM-DEC-1)"] * (str(d.loc["ответ Ж-268", "value"]) != ("да" if want == "1" else "нет"))
    text = str(d.loc["AM-DEC", "text"])
    bad += ["текст AM-DEC-1/2 без «предложение владельцу» при подтверждении или с ним без подтверждения"] * (want in "12" and ("предложение владельцу" in text) != all(conf.values()))
    bad += ["текст AM-DEC без оговорки о замене S-RCK"] * ("не заменяется без решения владельца" not in text)
    y = t["years"]
    bad += ["Σ вкладов %s ≠ Δ: %s к %s" % (kd, s, b) for (s, b, kd), gr in y[(y["base"] != "-") & y["kind"].isin(("period", "half"))].groupby(["series", "base", "kind"]) if abs(gr["contrib_pct"].sum() - gr["delta_total_pct"].iloc[0]) > 1e-12]
    lz, lb = NS.qlike(rv, F[AM]), NS.qlike(rv, F["S-RCK"])
    k = ~(tp == pd.Timestamp("2022-02-24"))
    got = float(y[(y["series"] == AM) & (y["base"] == "S-RCK") & (y["period"] == "no_day 2022-02-24")]["delta_pct"].iloc[0])
    bad += ["срез без 2022-02-24 ≠ независимому"] * (abs(got - 100.0 * float((lz - lb)[k].sum()) / float(lb[k].sum())) > 1e-9)
    return bad + ["обрезка в основной Δ"] * (not (st[st["kind"] == "main"]["n"] == C.N_D).all())


def p_change(t: dict, inp: dict) -> list:
    c, a, r, bad = t["change"].set_index(["item", "scope", "key"])["value"], inp["frames"]["S-AM"], inp["frames"]["S-RCK"], []
    act = np.asarray(inp["d"] >= pd.Timestamp(C.ACTIVE_FROM))
    for item, x in (("ln(F_S-AM/F_S-RCK)", np.log(a["F"].to_numpy() / r["F"].to_numpy())), ("ln(C_S-AM/C_S-RCK)", np.log(a["C"].to_numpy() / r["C"].to_numpy())), ("pi_S-AM - pi_S-RCK", a["pi"].to_numpy() - r["pi"].to_numpy())):
        for sc, m in (("D_M", np.ones(len(x), bool)), ("active", act)):
            ok = abs(c[(item, sc, "sd")] - np.std(x[m])) < 1e-12 and abs(c[(item, sc, "share_abs_gt_1pct")] - np.mean(np.abs(x[m]) > 0.01)) < 1e-12 and abs(c[(item, sc, "q50")] - np.median(x[m])) < 1e-12
            bad += ["CHANGE %s %s ≠ независимому" % (item, sc)] * (not ok)
    for sc in ("D_M", "active"):
        bad += ["CHANGE: доли дисперсии уровня и остатка не складываются в 1 (%s)" % sc] * (abs(c[("split_lnF", sc, "share_sum_gap")]) > 1e-9)
    return bad + ["CHANGE: число дат с усечённым окном 22 ≠ данным feat"] * (c[("trunc22", "D_M", "n_dates")] != float(inp["feat"]["trunc22"].astype(bool).sum()))


def p_key(t: dict, rep, ckpt, tx: dict) -> list:
    cp = json.loads(ckpt.read_text(encoding="utf-8")) if ckpt.exists() else {}
    k, bad = cp.get(C.KEY), []
    if not k:
        return ["ключа S.AM.eval нет"]
    pt = lambda s: dt.datetime.strptime(s, "%d.%m.%Y %H:%M:%S")
    bad += ["S.AM.eval не позже регистрации S.AM.registered"] * (not (C.REG in cp and pt(cp[C.REG]["registered_at"]) < pt(k["written_at"])))
    first = min((dt.datetime.fromtimestamp((rep / n).stat().st_mtime) for n in tx if (rep / n).exists()), default=None)
    bad += ["ключ S.AM.eval позже самой ранней таблицы"] * (first is not None and pt(k["written_at"]) > first.replace(microsecond=0) + dt.timedelta(seconds=1))
    bad += ["хэш таблицы %s ≠ ключу" % n for n, v in tx.items() if k["outputs"].get(n) != hashlib.sha256(v.encode("utf-8")).hexdigest()]
    bad += ["n_holm в ключе S.AM.eval ≠ S.AM.registered"] * ((k.get("n_holm"), k.get("n_holm_wide")) != (cp[C.REG]["n"], cp[C.REG]["n_wide"]))
    d = pd.read_csv(rep / "S_AM_DEC.csv", comment="#").set_index("id") if (rep / "S_AM_DEC.csv").exists() else None
    bad += ["решение и ответ в ключе ≠ таблице DEC"] * (d is not None and (k.get("decision"), k.get("answer")) != (str(d.loc["AM-DEC", "value"]), str(d.loc["ответ Ж-268", "value"])))
    return bad + ["первая строка таблицы не пометка"] * (not all(v.startswith(MARK) for v in tx.values()))


def problems(t: dict, inp: dict, rep, ckpt, tx: dict) -> list:
    return p_const() + p_dates(inp) + p_qlike(t, inp) + p_stats(t, inp) + p_dec(t, inp) + p_change(t, inp) + p_key(t, rep, ckpt, tx)
