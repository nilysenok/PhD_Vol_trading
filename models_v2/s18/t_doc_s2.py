"""S-T-DOC: разделы 4–7 отчёта `S_TL_REPORT.md`: защита А и Б, статистика, годы и концентрация, диагностика. Числа — только из таблиц `S_TL_*.csv`."""
from __future__ import annotations

from models_v2.s18.t_doc_fmt import c6, cap, f6, g, pv, table, v6

TS = ("S-RCKT", "S-RCKTp", "S-RCKTs", "S-RCKT0", "S-RCDT")


def dm_cap(t: dict) -> str:
    tb = t["table"]
    return cap(tb["first_tplus"].iloc[0], tb["last_tplus"].iloc[0], tb["n"].iloc[0])


def section4(t: dict) -> list:
    rows = [[r["set"], r["id"], r["condition"], v6(r["value"]), g(r["threshold"]), r["passed"]] for _, r in t["guard"].iterrows()]
    return ["## 4. Защита: два набора (разд. 9.2; пороги этапа S без изменений) — S-RCKT (%s)" % dm_cap(t), table(["набор", "id", "условие", "значение", "порог", "выполнено"], rows), ""]


def stats_table(s) -> str:
    rows = [[r["kind"], r["window"], "%s против %s" % (r["series"], r["base"]), int(r["n"]), "%s…%s" % (r["first"], r["last"]), int(r["lag"]), c6(r["delta_pct"], r["lo90"], r["hi90"]),
             pv(r["p_boot"]), pv(r["p_dm"]), pv(r["p_dm_lag5"]), pv(r["p_spa_c"]), pv(r["p_stepm"]), pv(r["p_holm_N"]), pv(r["p_holm_Nwide"])] for _, r in s.iterrows()]
    return table(["вид", "окно", "сравнение", "n", "t⁺", "лаг NW", "Δ, % [90 %]", "p бутстрап", "p DM (NW-8 / NW-7)", "p DM NW-5", "p SPA", "p StepM", "p Холма N", "p Холма N_wide"], rows)


def spa_tables(sp) -> list:
    fam, can = sp[sp["kind"] == "family"], sp[sp["kind"] == "candidate"]
    fr = [[r["block"], r["benchmark"], r["candidates"], g(r["T"]), pv(r["p_l"]), pv(r["p_c"]), pv(r["p_u"]), int(r["B"]), int(r["mean_block"])] for _, r in fam.iterrows()]
    cr = [[r["block"], r["benchmark"], r["candidates"], g(r["t_stat"]), g(r["dbar"]), g(r["omega"]), pv(r["p_stepm"]), r["stepm_reject"]] for _, r in can.iterrows()]
    return ["SPA (studentized), основной p — p_c (Hansen consistent); блоки: а — {S-RCKT} к S-RCK, б — {S-RCKT} к А1, в — пять рядов к S-RCK, г — слои X1:",
            table(["блок", "бенчмарк", "кандидаты", "T", "p_l", "p_c", "p_u", "B", "блок бутстрапа"], fr), "", "StepM по кандидатам:", table(["блок", "бенчмарк", "кандидат", "t", "dbar", "omega", "p StepM", "отвергнут"], cr), ""]


def power_table(pw) -> str:
    rows = [[r["series"], r["base"], r["window"], int(r["n"]), g(r["sigma_lr"]), f6(r["effect_pct"]), g(r["n_p05"]), g(r["n_p08"]), g(r["n_p05_hyp1pct"]), g(r["n_p08_hyp1pct"])] for _, r in pw.iterrows()]
    return table(["ряд", "база", "окно", "n", "σ_LR", "наблюдаемый эффект, %", "n для мощности 0,5", "n для 0,8", "n_p05_hyp1pct", "n_p08_hyp1pct"], rows)


def section5(t: dict, cp: dict) -> list:
    s, m = t["stats"], t["mcs"]
    mr = [[r["series"], "%.6f" % r["mean_qlike"], pv(r["p"]), r["in_mcs"], int(r["n_used"])] for _, r in m.iterrows()]
    return ["## 5. Статистика: DM, Холм, SPA, MCS, мощность (D_M, %s)" % dm_cap(t),
            "DM Ньюи–Уэста односторонний, NW-8 для основного окна (NW-7 — половины, справочно NW-5); Холм с N своей регистрации — N = %d, N_wide = %d (ключ `S.T.registered`), семейство m = %d; p Холма усечён единицей." % (cp["S.T.registered"]["n"], cp["S.T.registered"]["n_wide"], int(s["m_family"].dropna().iloc[0])),
            "Окна: `main` — основное (D_M), `window` — половины h1 / h2, `reference` — контроли и абляции (справочно, p сырые, критериев не получают), `active` — общее активное окно с 2020-08-03.", stats_table(s), ""] + spa_tables(t["spa"]) + [
            "MCS 90 %% (T_max), 14 рядов, %s:" % dm_cap(t), table(["ряд", "средний QLIKE", "p", "в MCS", "n"], mr), "",
            "Мощность — оценка, **разработочный результат** (не OOS): σ_LR разности, наблюдаемый эффект, число пар для мощности 0,5 и 0,8. Недостаточная мощность не означает, что улучшение невозможно, и не превращает отсутствие значимости в вывод об отсутствии эффекта.", power_table(t["power"]), ""]


def years_table(y, base: str) -> str:
    r = y[(y["series"] == "S-RCKT") & (y["base"] == base) & y["kind"].isin(["period", "half"])]
    rows = [[x["kind"], x["period"], int(x["n"]), "%.6f" % x["q_series"], "%.6f" % x["q_base"], f6(x["delta_pct"]), f6(x["contrib_pct"])] for _, x in r.iterrows()]
    per = r[r["kind"] == "period"]
    tot = float(r["delta_total_pct"].iloc[0])
    return table(["вид", "период", "n", "Q(S-RCKT)", "Q(база)", "Δ, %", "вклад в Δ, %"], rows) + "\n\nΣ вкладов периодов = %s, Δ всего = %s (разность %.1e)." % (f6(per["contrib_pct"].sum()), f6(tot), abs(per["contrib_pct"].sum() - tot))


def conc_table(c, base: str) -> str:
    r = c[(c["series"] == "S-RCKT") & (c["base"] == base)]
    return table(["показатель", "ключ", "значение"], [[x["item"], g(x["key"]) if x["key"] == x["key"] else "—", g(x["value"])] for _, x in r.iterrows()])


def section6(t: dict) -> list:
    out = ["## 6. Годы и концентрация (S-RCKT; D_M, %s; периоды — по t⁺, у каждой строки свой n)" % dm_cap(t),
           "Вклады лет суммируются в Δ (допуск 1e-12 проверяет `t_eval --check`); срезы: без 2022-02-24, без самого влиятельного дня, без самого влиятельного года, Δ_trim (K = 22 с каждой стороны, база — оставшиеся даты, n — в строках `n_slice`)."]
    for base, lab in (("S-RCK", "к S-RCK"), ("S-RCKTp", "к А1 (S-RCKTp)")):
        out += ["", "### Δ %s: периоды и половины" % lab, years_table(t["years"], base), "", "### Δ %s: концентрация и срезы" % lab, conc_table(t["conc"], base)]
    return out + [""]


def decomp_table(p) -> str:
    rows = []
    for v in TS:
        d = p[(p["variant"] == v) & (p["kind"] == "decomp_vs_RCK")].set_index("item")["value"]
        rows.append([v, f6(d["total"]), f6(d["frozen_pi"]), f6(d["layer_reaction"])])
    return table(["ряд", "Δ F к S-RCK, % (полный)", "при замороженном π (F_fr), %", "реакция слоя доверия, %"], rows)


def lnratio_table(p) -> str:
    rows = []
    for v in TS:
        s = p[(p["variant"] == v) & (p["kind"] == "lnratio")]
        q = s[s["item"] == "q"].set_index("key")["value"]
        sh = s[s["item"] == "share_abs_gt_1e-3"]["value"].iloc[0]
        n = s[s["item"] == "n_active_dates"]["value"].iloc[0]
        rows.append([v, int(float(n))] + [g(q[k]) for k in ("q01", "q05", "q50", "q95", "q99")] + [g(sh)])
    return table(["ряд", "активных дат", "q01", "q05", "q50", "q95", "q99", "доля дат с модулем ln(C_T/C_R) > 1e-3"], rows)


def section7(t: dict) -> list:
    d, v = t["dec"].set_index("id"), t["c0"].set_index("item")["value"].astype(float)
    return ["## 7. Диагностика (D_M, %s; справочно, условий нет)" % dm_cap(t),
            "- А2 (контроль а, константа): Δ(S-RCKT0 к S-RCK) = %s %%; сводится ли к сдвигу уровня — значение показано, вывод о причине не делается." % v6(d.loc["Δ(А2 к S-RCK)", "value"]),
            "- А3 (без структуры): Δ(S-RCDT к S-RCKT) = %s %% (в %% QLIKE S-RCKT)."% v6(d.loc["Δ(А3 к S-RCKT)", "value"]),
            "- А1b (сдвиг на 252 сессии): Δ(S-RCKT к S-RCKTs) = %s %% (положительное значение — S-RCKT численно не ниже)." % v6(d.loc["T против А1b", "value"]),
            "- А4 (обратное направление, метки S0–2026, не прогноз): доля ℓ^rev/Σf² = %s против ℓ/(c + p) = %s — по данным C0; направление ведущего не выводится." % (g(v["diag_a4_share_rev_f2"]), g(v["diag_ell_share_of_cp"])),
            "- Доля месяцев с δ ≠ 0 у S-RCKT: %s." % g(d.loc["доля месяцев δ ≠ 0", "value"]), "",
            "Эффект при замороженном π и реакция слоя (сумма двух частей = полный Δ):", decomp_table(t["params"]), "",
            "Распределение ln(C_T/C_R) на активных датах (с 2020-08-03; до включения C_T = C_R копией):", lnratio_table(t["params"]), ""]
