"""S-TA-DOC (Ж-269 п. 6; `S_TA_SPEC.md` разд. 6.4, 6.5, 6.7): разделы 1–6 отчёта `S_TA_REPORT.md` — чистые функции по таблицам `S_TA_*.csv` и ключам; ничего не читают и не пишут сами.
Ни одно число не вписано вручную; формулировки вердикта — кодом `verdict` по Δ и p (№ 182 б). Продолжение — `ta_doc_sec2` (разделы 7–11).
Публичное API: `num`, `tab`, `fl`, `verdict`, `dec_code`, `sec_result`, `sec_table`, `sec_ctrl`, `sec_years`, `sec_extreme`, `sec_change`; константы `B4`, `B6`, `SER`, `ALPHA`."""
from __future__ import annotations

import math
import re

import pandas as pd

ALPHA = 0.05
B4 = ("S-RCK", "S-TAC", "S-TAX", "S-TAP")
B6 = ("S-RCD", "X1", "W5-G", "K1", "K2", "K3")
SER = ("S-TA", "S-TAC", "S-TAX", "S-TAP", "S-RCK", "S-RCD", "X1", "W5-G", "K1", "K2", "K3")
SEP = {"H-TA1": "общий эффект над S-RCK", "H-TA2": "скорость, зависящая от активности, сверх сопоставимой постоянной скорости (S-TAC: средняя активность, ā из закрытых пар)",
       "H-TA3": "скорость сверх активности как признака доверия (S-TAX: часы в логите, скорость обычная)", "H-TA4": "соответствие часов датам: часы, сдвинутые на 252 сессии (S-TAP), не хуже",
       "LVL": "помесячный сдвиг статического уровня доверия (DX-LVL, диагностика, не прогноз)"}


def num(x, f="%.4g") -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else (f % x).replace(".", ",")


def fl(x) -> float:
    return float(str(x).replace(",", "."))


def tab(head, rows) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def verdict(delta: float, p_holm: float, p_spa: float, base: str) -> str:
    if not delta < 0:
        return "численно не лучше %s; не подтверждено" % base
    if p_holm < ALPHA and p_spa < ALPHA:
        return "лучше %s; подтверждено (p Холма N < 0,05 и p SPA < 0,05)" % base
    return "численно лучше %s; не подтверждено (p Холма N ≥ 0,05 или p SPA ≥ 0,05)" % base


def dec_code(p: dict) -> str:
    """Разд. 6.6 по порядку; p — булевы H-TA1…H-TA4, LVL, «А», «Б»."""
    if not p["H-TA1"]:
        return "TA-DEC-5"
    if not (p["H-TA2"] and p["H-TA3"] and p["LVL"]):
        return "TA-DEC-3"
    if not p["H-TA4"]:
        return "TA-DEC-4"
    return "TA-DEC-1" if p["А"] and p["Б"] else "TA-DEC-2"


def _ci(r, lo="lo90", hi="hi90") -> str:
    return "[%s; %s]" % (num(r[lo], "%+.3f"), num(r[hi], "%+.3f"))


def sec_result(d: dict) -> list:
    t, st = d["t"], d["t"]["stats"]
    m = st[st["kind"] == "main"].set_index("base")
    dec = t["dec"].set_index("id")
    ok = lambda r: float(r["delta_pct"]) < 0
    nneg = sum(ok(m.loc[b]) for b in m.index)
    nconf = sum(verdict(float(m.loc[b, "delta_pct"]), float(m.loc[b, "p_holm_N"]), float(m.loc[b, "p_spa_c"]), b).startswith("лучше") for b in m.index)
    L = ["Решение пилота (`S_TA_DEC.csv`, код выведен из таблиц): **%s** — %s" % (dec.loc["TA-DEC", "value"], dec.loc["TA-DEC", "text"]), "",
         "S-TA против десяти баз семейства Холма (m = %d, N = %d): Δ < 0 у %d из %d баз; число подтверждённых (p Холма и p SPA < 0,05): %d из %d. Δ в %% QLIKE базы, минус — меньше потеря; 90 %% интервал — стационарный бутстрап (блок %d, B = %d)." % (
             d["ev"]["m_family"], d["ev"]["n_holm"], nneg, len(m), nconf, len(m), d["ev"]["boot_block"], d["ev"]["boot"]), ""]
    L += tab(("база", "Δ, %", "90 % интервал", "p Холма (N)", "p SPA", "вывод кодом (разд. 6.5)"), [
        (b, num(r["delta_pct"], "%+.3f"), _ci(r), num(r["p_holm_N"], "%.4g"), num(r["p_spa_c"], "%.4g"), verdict(float(r["delta_pct"]), float(r["p_holm_N"]), float(r["p_spa_c"]), b)) for b, r in m.iterrows()])
    ref = st[st["kind"] == "reference"]
    L += ["Справочные пары (критериев не получают; p сырой DM, без поправки):", ""]
    L += tab(("пара", "Δ, %", "90 % интервал", "p DM (сырой)", "что это"), [(r["hypothesis"].replace("|", " к "), num(r["delta_pct"], "%+.3f"), _ci(r), num(r["p_dm"], "%.4g"), {
        "S-TAC": "сопоставимая постоянная скорость (средняя активность); подтверждающая формулировка не применяется", "S-TAX": "активность как признак доверия при обычной скорости",
        "S-TAP": "сдвинутая активность", "S-TA": "помесячный сдвиг статического уровня доверия"}[r["series"]]) for _, r in ref.iterrows()])
    return L


def sec_table(d: dict) -> list:
    tb = d["t"]["table"]
    tb = tb[tb["role"] == "main"].set_index("series").loc[list(SER)]
    L = ["Абсолютные QLIKE одиннадцати рядов на общих датах D_M (обычная QLIKE, среднее дневных потерь, без обрезки); Δ строки к колонке: 100·(Q(ряд)/Q(база) − 1), %; в скобках 90 % интервал.", ""]
    L += tab(("ряд", "QLIKE", "n", "первая t⁺", "последняя t⁺"), [(s, num(r["qlike"], "%.6f"), int(r["n"]), r["first_tplus"], r["last_tplus"]) for s, r in tb.iterrows()])
    for bs in (B4, B6):
        L += tab(("ряд",) + tuple("Δ к %s" % b for b in bs), [(s,) + tuple("—" if s == b else "%s %s" % (num(r["d_%s_pct" % b], "%+.3f"), _ci(r, "lo90_%s" % b, "hi90_%s" % b)) for b in bs) for s, r in tb.iterrows()])
    return L


def sec_ctrl(d: dict) -> list:
    dec = d["t"]["dec"].set_index("id")
    rows = [(i, SEP[i], num(float(dec.loc[i, "value"]), "%+.3f"), "выполнено" if float(dec.loc[i, "value"]) < 0 else "не выполнено") for i in ("H-TA1", "H-TA2", "H-TA3", "H-TA4", "LVL")]
    L = ["Каждый контроль убирает одну часть конструкции; условие выполнено, если Δ S-TA к ряду < 0.", ""] + tab(("id", "что разделяет", "Δ S-TA, %", "условие Δ < 0"), rows)
    L += ["S-TAC против S-RCK (справочно): это сопоставимая постоянная скорость; её отличие от S-RCK не приписывается зависимости скорости от активности и не получает подтверждающей формулировки.", ""]
    shown = d["t"]["dec"]
    L += ["Показ (`S_TA_DEC.csv`, строки «показ»): " + "; ".join("%s = %s" % (r["condition"], num(float(r["value"]), "%.4f")) for _, r in shown[shown["id"] == "показ"].iterrows()) + ".", ""]
    return L


def sum_gap(y) -> tuple:
    """(максимум |Σ вкладов лет − Δ|, максимум отношения к допуску 1e-10·max(1; |Δ|)) по всем парам YEARS (CSV хранит 12 значащих цифр)."""
    gs = [(abs(g["contrib_pct"].sum() - g["delta_total_pct"].iloc[0]), g["delta_total_pct"].iloc[0]) for _, g in y[(y["kind"] == "period") & (y["base"] != "-")].groupby(["series", "base"])]
    return max(a for a, _ in gs), max(a / (1e-10 * max(1.0, abs(t))) for a, t in gs)


def _pivot(y, kinds, key, cols):
    return {(r["period"], r["base"]): r for _, r in y[(y["series"] == "S-TA") & (y["kind"].isin(kinds)) & (y["base"].isin(cols))].iterrows()}


def sec_years(d: dict) -> list:
    y = d["t"]["years"]
    p = _pivot(y, ("period", "half"), "delta_pct", B4)
    per = [k[0] for k in p if k[1] == "S-RCK"]
    L = ["Годы и половины (S-TA; Δ в % QLIKE базы; вклад к S-RCK — вклад периода в общую Δ, Σ вкладов по периодам = Δ).", ""]
    L += tab(("период", "n", "Q(S-TA)") + tuple("Δ к %s" % b for b in B4) + ("вклад к S-RCK",), [(k, int(p[(k, "S-RCK")]["n"]), num(p[(k, "S-RCK")]["q_series"], "%.5f")) + tuple(num(p[(k, b)]["delta_pct"], "%+.3f") for b in B4) + (num(p[(k, "S-RCK")]["contrib_pct"], "%+.4f"),) for k in per])
    gap, ratio = sum_gap(y)
    L += ["Максимум |Σ вкладов лет − Δ| по всем парам таблицы: %s (допуск 1e-12 от значений полной точности; CSV хранит 12 значащих цифр, поэтому допуск для сверки по файлу — 1e-10·max(1; |Δ|): %s)." % (num(gap, "%.2e"), "выполнено" if ratio <= 1 else "не выполнено"), ""]
    s = _pivot(y, ("slice",), "delta_pct", B4)
    names = list(dict.fromkeys(k[0] for k in s))
    L += ["Срезы (S-TA; Δ в % QLIKE базы на дате среза):", ""] + tab(("срез", "n (к S-RCK)") + tuple("Δ к %s" % b for b in B4), [(k, int(s[(k, "S-RCK")]["n"])) + tuple(num(s[(k, b)]["delta_pct"], "%+.3f") for b in B4) for k in names])
    return L


def sec_extreme(d: dict) -> list:
    y = d["t"]["years"]
    top = y[(y["series"] == "S-TA") & (y["base"] == "S-RCK") & (y["kind"] == "top22")]
    tr = y[(y["series"] == "S-TA") & (y["kind"] == "slice") & (y["period"].str.startswith("trim"))].set_index("base")
    tot = float(y[(y["series"] == "S-TA") & (y["base"] == "S-RCK") & (y["kind"] == "period")]["delta_total_pct"].iloc[0])
    L = ["Δ_trim (K = %d дат с наибольшим |вкладом| с каждой стороны отброшены; база — %d дат): " % (d["ev"]["ktrim"], int(tr.loc["S-RCK", "n"])) + "; ".join("к %s %s %%" % (b, num(tr.loc[b, "delta_pct"], "%+.4f")) for b in tr.index) + ".", ""]
    L += ["%d дат с наибольшим |вкладом| в Δ S-TA к S-RCK (сумма вкладов %s %% при полной Δ %s %%):" % (len(top), num(top["contrib_pct"].sum(), "%+.4f"), num(tot, "%+.4f")), ""]
    return L + tab(("№", "дата t⁺", "вклад, %"), [(i + 1, r["period"], num(r["contrib_pct"], "%+.4f")) for i, (_, r) in enumerate(top.iterrows())])


def sec_change(d: dict) -> list:
    c, pr = d["t"]["change"], d["t"]["params"]
    L = ["Разд. 6.4 (Ж-269 п. 6): фактическое изменение доверия π и прогноза ln F у каждого ряда против S-RCK на %d датах; квантили 1, 5, 50, 95, 99 %%." % d["ev"]["n"], ""]
    ks = ("q01", "q05", "q50", "q95", "q99", "sd", "share_abs_gt_1pct")
    f = lambda v, k: num(v, "%.4f") if k != "share_abs_gt_1pct" else num(100 * v, "%.2f") + " %"
    sel = lambda var, it, sc: {r["key"]: r["value"] for _, r in c[(c["variant"] == var) & (c["item"] == it) & (c["scope"] == sc)].iterrows()}
    L += tab(("ряд", "величина") + ks[:-1] + ("доля дней |Δ| > 1 %",), [(v, it) + tuple(f(sel(v, it, "D_M")[k], k) for k in ks) for v in ("S-TA", "S-TAC", "S-TAX", "S-TAP") for it in ("pi - pi_S-RCK", "ln(F/F_S-RCK)")])
    L += ["S-TA, ln(F/F_S-RCK) по годам и состояниям (N — спокойное, E — экстремальное):", ""]
    L += tab(("срез", "n", "q05", "q50", "q95", "sd", "доля дней |Δ| > 1 %"), [(sc, int(g["n"]), num(g["q05"], "%.4f"), num(g["q50"], "%.4f"), num(g["q95"], "%.4f"), num(g["sd"], "%.4f"), num(100 * g["share_abs_gt_1pct"], "%.2f") + " %") for sc in dict.fromkeys(c[c["scope"] != "D_M"]["scope"]) for g in [sel("S-TA", "ln(F/F_S-RCK)", sc)]])
    g = sel("S-TA", "split_lnF", "D_M")
    L += ["Разложение ln(F_S-TA/F_S-RCK) на помесячное среднее и остаток: дисперсия %s; доля помесячного среднего (связь с DX-LVL) %s; доля остатка %s; сумма долей − 1 = %s." % (num(g["var_total"], "%.3e"), num(g["share_level"], "%.4f"), num(g["share_resid"], "%.4f"), num(g["share_sum_gap"], "%.1e")), ""]
    ad = pr[pr["kind"] == "alpha_days"]
    L += ["Выбранные α по рядам и состояниям (доля дней сетки):", ""] + tab(("ряд", "состояние", "0,01", "0,02", "0,05"), [(v, it) + tuple(num(float(ad[(ad["variant"] == v) & (ad["item"] == it) & (ad["key"].astype(str) == k)]["value"].iloc[0]), "%.4f") for k in ("0.01", "0.02", "0.05")) for v in ("S-TA", "S-TAC", "S-TAX", "S-TAP") for it in ("state N", "state E")])
    ae = pr[pr["kind"] == "alpha_eff_mean"]
    yrs = list(dict.fromkeys(ae["item"]))
    L += ["Среднее α_eff по годам:", ""] + tab(("год",) + SER[:4], [(i.replace("year ", ""),) + tuple(num(float(ae[(ae["variant"] == v) & (ae["item"] == i)]["value"].iloc[0]), "%.4f") for v in SER[:4]) for i in yrs])
    ab = pr[pr["kind"] == "abar_mean"]
    L += ["ā у S-TAC (среднее по годам и состояниям):", ""] + tab(("год и состояние", "ā"), [(r["item"], num(r["value"], "%.4f")) for _, r in ab.iterrows()])
    bm = pr[pr["kind"] == "b_months"]
    L += ["Помесячный коэффициент b у S-TAX (число месяцев): " + "; ".join("%s: %s" % (r["item"], num(r["value"], "%.6g")) for _, r in bm.iterrows()) + ".", ""]
    return L
