"""S-B10-EVAL-2: разделы 5–9 отчёта `S_B10_REPORT.md` (статистика; годы и срезы; устойчивость параметров; интерпретация вклада π и C — контрасты, разложение, COMP, нулевое распределение; параметры) — строки из таблиц; чисел, вписанных вручную, нет.
Публичное API: `stats_lines(t, st)`, `years_lines(t)`, `slices_lines(t, tb)`, `stability_lines(sb)`, `contrast_lines(t, d, c, null)`, `params_lines(t)`, `null_check(d, null)`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s18.b10_doc_s1 import CONTRASTS, PARAM_NOTE, stat_table
from models_v2.s18.z_doc_fmt import cap, fv, md, pv, sgn

PAIRS = tuple(("S-B10", b) for b in ("S-RCK", "S-B10P", "S-B10C", "S-B10S", "S-B10F", "S-RCD", "W5-G"))
SLICES = (("no_day", "без t⁺ = 2022-02-24"), ("no_year", "без 2022 года"), ("no_top_day", "без самого влиятельного дня"), ("no_top_year", "без самого влиятельного календарного года"), ("trim", "симметричная обрезка (только диагностика)"))
STAB_ITEMS = ("n_months", "share_lam_pos", "share_b_nonzero", "share_theta_nonzero", "div_share", "n_distinct_max", "sign_hold_0", "sign_hold_1", "b_med_0", "b_med_1", "share_b_neg_0", "share_b_neg_1", "mean_abs_db_0", "mean_abs_db_1")
MONTH_COLS = ("refit_B", "lam", "b_0", "b_1", "om_b_max", "dlnC_med", "n_runs", "n_near", "n_distinct", "b_ptp_near", "spread")


def stats_lines(t: dict, st: pd.DataFrame) -> list:
    m, k = st[st["kind"] == "main"], st.iloc[0]
    cols = {"hypothesis": "%s", "delta_pct": "%+.4f", "lo90": "%+.4f", "hi90": "%+.4f", "p_boot": "%.4f", "p_dm": "%.4f", "p_dm_lag5": "%.4f", "p_holm_N": "%.4f", "p_holm_Nwide": "%.4f", "p_spa_c": "%.4f", "p_spa_block": "%s", "verdict": "%s"}
    small = {"hypothesis": "%s", "window": "%s", "n": "%d", "first": "%s", "last": "%s", "delta_pct": "%+.4f", "lo90": "%+.4f", "hi90": "%+.4f", "p_dm": "%.4f"}
    sp, mc, pw = t["spa"], t["mcs"], t["power"]
    out = ["Лаг DM NW-%d (NW-5 — справочно), бутстрап стационарный (B = %d); Холм m = %d, N = %d, N_wide = %d; SPA — студентизированный (Hansen 2005), p_c; D_M: %s." % (k["lag"], k["B"], k["m_family"], k["n_holm"], k["n_holm_wide"], cap(m["first"].iloc[0], m["last"].iloc[0], m["n"].iloc[0])), "",
           md(m, cols), "", "Половины (без Холма) и общее активное окно:", md(st[st["kind"].isin(["window", "active"])], small), "",
           "SPA и StepM ((а) {S-B10} к S-RCK; (б) {S-B10} к S-B10P; (в) пять рядов Б10 к W5-G; (г) слои X1_B пяти рядов к X1):", md(sp, {"kind": "%s", "block": "%s", "benchmark": "%s", "candidates": "%s", "T": "%.4f", "p_l": "%.4f", "p_c": "%.4f", "p_u": "%.4f", "t_stat": "%+.4f", "p_stepm": "%.4f"}), "",
           "MCS 90 %% (T_max), %d рядов, только конечные положительные: %s." % (len(mc), cap(m["first"].iloc[0], m["last"].iloc[0], mc["n_used"].iloc[0])), md(mc, {"series": "%s", "mean_qlike": "%.6f", "p": "%.4f", "in_mcs": "%s"}), "",
           "Мощность (σ_LR — NW-8; n для мощности 0,5 / 0,8 при одностороннем α = 0,05; недостаточная мощность не означает, что улучшение невозможно):", md(pw, {c: ("%s" if c in ("series", "base", "window") else "%.5g") for c in pw.columns}), ""]
    return out


def years_lines(t: dict) -> list:
    y, out = t["years"], []
    for h, b in PAIRS:
        w = y[(y["series"] == h) & (y["base"] == b)]
        out += ["**%s против %s** (вклад = 100·Σ(l_h − l_b)/Σ l_b; Σ вкладов лет = Δ; минус — лучше):" % (h, b), md(w, {"period": "%s", "n": "%d", "q_series": "%.6f", "q_base": "%.6f", "delta_pct": "%+.4f", "contrib_pct": "%+.4f"}), ""]
    return out


def slices_lines(t: dict, tb: pd.DataFrame) -> list:
    c, rows = t["conc"], []
    for h, b in PAIRS:
        s = c[(c["series"] == h) & (c["base"] == b)]
        for it, lab in SLICES:
            v, n = s[s["item"] == it].iloc[0], s[(s["item"] == "n_slice") & (s["key"] == it)].iloc[0]
            rows.append({"пара": "%s к %s" % (h, b), "срез": lab, "ключ": "" if it == "trim" else v["key"], "дат": "%d" % n["value"], "знаменатель": "QLIKE %s на оставшихся %d датах" % (b, n["value"]), "Δ, %": sgn(v["value"])})
    return ["Срезы — только диагностика; основной Δ считается на всех датах D_M (%s)." % cap(tb["first_tplus"].iloc[0], tb["last_tplus"].iloc[0], tb["n"].iloc[0]), "", md(pd.DataFrame(rows), {c: "%s" for c in rows[0]}), ""]


def stability_lines(sb: pd.DataFrame) -> list:
    s = sb[sb["section"] == "summary"].pivot_table(index="series", columns="item", values="value", sort=False)
    s = s[[c for c in STAB_ITEMS if c in s.columns]].reset_index()
    mo = sb[(sb["series"] == "S-B10") & (sb["section"] == "month")].pivot_table(index="key", columns="item", values="value", sort=False).reset_index().rename(columns={"key": "refit_B"})
    rr = sb[sb["section"] == "rerun"][["item", "value"]]
    hs = sb[(sb["section"] == "hessian") & (sb["item"] == "max_abs_grad")]["value"].dropna()
    hh = sb[(sb["section"] == "summary") & sb["item"].str.startswith("hess")][["item", "value"]]
    return ["Значения параметров ниже — описательные. **%s.**" % PARAM_NOTE, "",
            "Сводка по активным месяцам рядов (b̂ ≠ 0: max_s |ω_s b̂_s| ≥ порога ε_b; θ̂ ≠ 0: медиана |ln C − ln C⁰| ≥ ε_θ; div_share — доля месяцев, где перезапуски в пределах 1e-8 от минимума L расходятся по b; sign_hold — доля месяцев λ* > 0 со знаком b̂_s как у медианы):",
            md(s, {c: ("%s" if c == "series" else "%.4g") for c in s.columns}), "",
            "Повтор S-B10 со стартами 5…9 (в памяти, ряд не записан; разности ln F — из `B10/_part/rerun_dlnF.parquet`):", md(rr, {"item": "%s", "value": "%.6g"}), "",
            "Справочно, не условие: корреляция b̂_s с направлением уровня C (θ_c0 + θ_p0) по обратной матрице Гессе L_R в финальной точке (только свободные параметры): %s; max |градиент| по свободным параметрам в финальных точках — %.3g (проверка, что потеря воспроизведена)." % (
                "; ".join("%s = %.4g" % (a, b) for a, b in hh.itertuples(index=False)), float(hs.max())), "",
            "S-B10 по месяцам переоценки (активные месяцы; ‹%s›):" % PARAM_NOTE, md(mo[[c for c in MONTH_COLS if c in mo.columns]], {c: ("%s" if c == "refit_B" else "%.4g") for c in MONTH_COLS if c in mo.columns}), ""]


def _dec(d: pd.DataFrame, ser: str, ref: str, sec: str) -> pd.DataFrame:
    return d[(d["series"] == ser) & (d["ref"] == ref) & (d["section"] == sec)].set_index("item")


def null_check(d: pd.DataFrame, null: pd.DataFrame) -> list:
    """Правила разд. 6.5: |Δ| реального контраста внутри [5 %; 95 %] распределения |Δ_null|; R_c реальный ≤ max R_c под нулём. Реальные величины — S-B10 к W5-G на активных датах (то же определение, что у Δ_null)."""
    rows, sd = [], null[null["kind"] == "seed"]
    for var, ser in (("b10", "S-B10"), ("b10p", "S-B10P")):
        a = np.abs(sd[sd["var"] == var]["qlike_rel_pct"].to_numpy(float))
        real = float(_dec(d, ser, "W5-G", "qlike").loc["dQ_S", "value"])
        lo, hi = np.quantile(a, 0.05), np.quantile(a, 0.95)
        rc, rcn = float(_dec(d, ser, "W5-G", "measure").loc["R_c", "value"]), float(sd[sd["var"] == var]["r_c"].max())
        rows.append({"ряд": ser, "реальный Δ к W5-G (активные даты), %": sgn(real), "квантиль 5 % модуля Δ_null": "%.4f" % lo, "квантиль 95 % модуля Δ_null": "%.4f" % hi,
                     "правило Δ": "не отличим от шума процедуры" if lo <= abs(real) <= hi else "вне [5 %; 95 %] |Δ_null|", "R_c реальный": pv(rc), "max R_c под нулём": pv(rcn),
                     "правило R_c": "сокращение частей в пределах шума процедуры" if rc <= rcn else "выше максимума под нулём"})
    return rows


def contrast_lines(t: dict, d: pd.DataFrame, c: pd.DataFrame, null: pd.DataFrame) -> list:
    st, cc = t["stats"], c[c["kind"] == "condition"]
    fi = d[d["item"] == "max_abs_resid"][["series", "ref", "value", "first", "last", "n"]].rename(columns={"value": "макс. модуль невязки"})
    ms = d[d["section"].isin(["measure", "qlike"])].pivot_table(index=["series", "ref"], columns="item", values="value", sort=False).reset_index()
    wa = d[d["item"] == "R_c"][["series", "ref", "first", "last", "n"]]
    ms = ms.merge(wa, on=["series", "ref"])
    ms = ms[["series", "ref", "first", "last", "n", "rho_PK_dates", "rho_PK_months", "R_c", "dQ_S", "dQ_P", "dQ_K", "dQ_PK", "I_Q"]]
    an = d[(d["section"] == "annual_pp") & (d["series"] == "S-B10") & (d["ref"] == "W5-G")].pivot_table(index="key", columns="item", values="value", sort=False).reset_index().rename(columns={"key": "год"})
    v = c[c["kind"] == "verdict"].iloc[0]
    ns = null[null["kind"] == "seed"]
    return ["Вклад π и C отделяется только контрастами рядов, не значениями параметров. Δ — в %% QLIKE базы, минус — лучше; D_M: %s." % cap(st[st["kind"] == "main"]["first"].iloc[0], st[st["kind"] == "main"]["last"].iloc[0], st[st["kind"] == "main"]["n"].iloc[0]), "",
            "### 8.1. Разделение эффектов (контрасты; строки «decomp» — Холм по 4 p, «main» — Холм по m = 10)", stat_table(st, CONTRASTS), "",
            "### 8.2. Точное разложение ln F (разд. 6.1): Δ_t = P_t (часть π) + K_t (часть C) + Bt_t (календарная поправка); невязка (D_M) и меры на активных датах рядов",
            md(fi, {"series": "%s", "ref": "%s", "макс. модуль невязки": "%.3g", "first": "%s", "last": "%s", "n": "%d"}), "",
            "Меры: ρ_PK — корреляция P и K по активным датам (и по помесячным суммам); R_c = 1 − Σ|P+K|/Σ(|P|+|K|); Δ_Q — вклад частей в QLIKE (% QLIKE ряда-референса; F^P: π̃ при C референса, F^K: C при π референса, оба с β ряда); I_Q = Δ_Q(P+K) − Δ_Q(P) − Δ_Q(K):",
            md(ms, {c: ("%s" if c in ("series", "ref", "first", "last") else "%d" if c == "n" else "%.5g") for c in ms.columns}), "",
            "Годовые суммы S-B10 против W5-G, п. п. ln F, активные даты (Pr — реакция состояния доверия на выпущенные C, Pb — обученный сдвиг; P = Pr + Pb):", md(an, {c: ("%s" if c == "год" else "%.4g") for c in an.columns}), "",
            "### 8.3. COMP (разд. 6.3) — S-B10 против W5-G, активные даты; пороги объявлены до счёта", md(cc[["item", "value", "threshold", "rule"]], {"item": "%s", "value": "%.5g", "threshold": "%.5g", "rule": "%s"}), "",
            "**COMP (код %d): %s.**" % (int(v["value"]), v["text"]), "",
            "Справочные строки (не условия): " + "; ".join("%s %s = %.4g" % (r["series"], r["item"], r["value"]) for _, r in c[c["kind"] == "reference"].iterrows()) + ".", "",
            "### 8.4. Нулевое распределение полной процедуры (разд. 6.5): синтетика, %d шумов; состояние пересчитано над RV_syn; Δ_null — QLIKE(процедура) − QLIKE(ноль) на активных датах, %% QLIKE(ноль)" % ns["seed"].nunique(),
            md(pd.DataFrame(null_check(d, null)), {c: "%s" for c in null_check(d, null)[0]}), "",
            "Оговорка о соразмерности: нуль — разность одной процедуры с нулём, реальные контрасты между обученными рядами шире примерно в √2; при %d шумах квантили 5 и 95 %% — фактически минимум и максимум |Δ_null|, вывод справочный, не тест." % ns["seed"].nunique(), "",
            "Нулевое распределение по seeds шума:", md(ns[["seed", "var", "n_active", "qlike_rel_pct", "share_nonzero", "rho_pk", "r_c"]], {"seed": "%d", "var": "%s", "n_active": "%d", "qlike_rel_pct": "%+.4f", "share_nonzero": "%.3f", "rho_pk": "%+.4f", "r_c": "%.4f"}), ""]


def params_lines(t: dict) -> list:
    p = t["params"]
    a = p[p["kind"].isin(["months", "lam", "spread", "b_share"])]
    q = p[(p["variant"] == "S-B10") & p["kind"].isin(["b_q", "theta_q"])]
    f = {"variant": "%s", "kind": "%s", "item": "%s", "key": "%s", "value": "%.4g"}
    return ["Описательно. **%s.** Квантили и доли ниже — по месяцам переоценки, не оценки истинных параметров." % PARAM_NOTE, "", md(a, f), "", "Квантили b̂ и θ̂ S-B10 по месяцам с λ* > 0 (описательно; %s):" % PARAM_NOTE, md(q, f), "",
            "Помесячный выбор (λ*, w_λ, G по блокам, c, m, κ, ω, b̂, θ̂, перезапуски) — в `S_B10_SEL.csv`.", ""]
