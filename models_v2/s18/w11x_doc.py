"""W11, роль M: `W11_REPORT.md` — числа только из таблиц `W11_MAIN.csv`, `W11_YEARS.csv`, `W11_DBASE.csv`, `W11_COEF.csv` (те же DataFrame, что пишутся в CSV; QLIKE W5-P2 — из `W5/P/EVAL_TABLE.csv`), текст — шаблон.
Пять уровней Ж-290 п. 6 — раздельно (разд. 7 плана). Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, после просмотра W8–W10; не независимое подтверждение."""
from __future__ import annotations

import re

import pandas as pd

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import w6dx_out as IO
from models_v2.s18.w10x_doc import f, pct, tab

ID = ("qlike_h", "qlike_b", "delta_pct", "lo90", "hi90", "p_dm", "p_dm_lag5", "p_boot")
FORBID = [r"(?<!не )новый метод", r"(?<!не )строг\w+ факторн\w+ эксперимент", r"(?<!не )замен\w*", r"сумм\w+\s+(?:Δ|улучшени\w+|процент\w+)", r"победител\w+(?!\s+не\s)"]


def scan(text: str) -> list:
    """Запреты отчёта (№ 187): без учёта регистра; отрицание «не …» разрешено."""
    return [m.group(0) for p in FORBID for m in re.finditer(p, text, re.I)]


def verdict(delta, p_dm, p_holm, p_spa, name: str = "") -> str:
    """Разд. 7 плана: «подтверждено» = Δ < 0 ∧ p Холма N < 0,05 ∧ p SPA < 0,05 (№ 158); номинально = Δ < 0 ∧ p DM < 0,05; знак — минус лучше (№ 125/140)."""
    pre = name + ": " if name else ""
    if not delta < 0:
        return pre + "пользы не показала (Δ ≥ 0)"
    if p_holm < S.ALPHA and p_spa < S.ALPHA:
        return pre + "подтверждено (p Холма N < 0,05 и p SPA < 0,05) на изученной истории, после просмотра W8–W10; не независимое подтверждение"
    if p_dm < S.ALPHA:
        return pre + "номинально (p DM < 0,05); не подтверждено (p Холма N ≥ 0,05 или p SPA ≥ 0,05)"
    return pre + "численно лучше, номинально не значимо (p DM ≥ 0,05)"


def ident(r: dict, f_, what: str) -> str:
    bad = [c for c in ID if not IO.same(r[c], f_[c])] + (["n"] if int(r["n"]) != int(f_["n"]) else [])
    if bad:
        raise SystemExit("%s: строка модуля ≠ строке оценщика по %s — отказ" % (what, bad))
    return "= %s" % what


def ident_table(r: dict, tb: pd.DataFrame) -> str:
    """H-Z:eff-S: QLIKE h и b = столбцу qlike `W8/S/EVAL_TABLE.csv` до 12 значащих цифр."""
    if not (IO.same(r["qlike_h"], tb.at[r["series"], "qlike"]) and IO.same(r["qlike_b"], tb.at[r["base"], "qlike"])):
        raise SystemExit("H-Z:eff-S: QLIKE ≠ W8/S/EVAL_TABLE.csv — отказ")
    return "= W8/S/EVAL_TABLE.csv (qlike, 12 цифр); строки оценщика нет"

def abs_(x) -> str:
    return f(x, "%+.3e")


def main_table(m: pd.DataFrame, blocks: tuple) -> str:
    rows = [[r.hypothesis, "%s против %s" % (r.series, r.base), f(r.qlike_h, "%.6f"), f(r.qlike_b, "%.6f"), abs_(r.dq_abs), pct(r.delta_pct), "[%s; %s]" % (pct(r.lo90), pct(r.hi90)), f(r.p_dm),
             f(r.p_boot), f(r.p_spa_c), f(r.p_adj), f(r.p_holm_wave), r.adj] for r in m[m["block"].isin(blocks)].itertuples()]
    return tab(["строка", "ряд против базы", "QLIKE ряда", "QLIKE базы", "QLIKE ряда − базы", "Δ", "90 % интервал", "p DM (исх.)", "p бутстрапа", "p SPA", "p скорр.", "p Холма волны (m = 2)", "поправка"], rows)


def dbase_text(db: pd.Series) -> str:
    side = "ниже (в пользу прямого обучения)" if db.dbar < 0 else "выше"
    out = "d̄ = %s в абсолютных единицах QLIKE: разность QLIKE «прямое − распределительное» над W1-A %s, чем над S-RCK, на %s. " % (abs_(db.dbar), side, f(abs(db.dbar), "%.3e"))
    if db.p_two < 0.05:
        return out + "Эффект способа обучения зависит от основы — только номинально (p двуст. < 0,05; не подтверждение после поиска и не взаимодействие факторного плана)."
    return out + "Различие эффектов не обнаружено (p двуст. ≥ 0,05; это не доказательство равенства)."


def dbase_section(db: pd.Series, y: pd.DataFrame) -> str:
    t = tab(["показатель", "значение"], [["e_A = Q(S1cA) − Q(U1n)", abs_(db.e_A)], ["e_S = Q(S1c) − Q(S2n)", abs_(db.e_S)], ["b_dir = Q(S1cA) − Q(S1c) (основа при прямом)", abs_(db.b_dir)],
            ["b_dist = Q(U1n) − Q(S2n) (основа при распределительном)", abs_(db.b_dist)], ["d̄ = mean d_t", abs_(db.dbar)], ["интервал 90 % (бутстрап)", "[%s; %s]" % (abs_(db.lo90), abs_(db.hi90))],
            ["z (NW лаг %d)" % db.lag, f(db.z)], ["p двуст., DM лаг 8 / лаг 5", "%s / %s" % (f(db.p_two), f(db.p_two_lag5))], ["p бутстрапа двуст.", f(db.p_boot_two)],
            ["Бонферрони N = %d (от p двуст.)" % db.n_holm, f(db.p_bonf_N)], ["дат с d_t = 0 (≥ 649 ранних)", "%d" % db.n_zero], ["вклад 24.02.2022 (d_t/n)", abs_(db.c_day_20220224)],
            ["d̄ без 24.02.2022 (n = %d) / p двуст." % db.n_wo_day, "%s / %s" % (abs_(db.dbar_wo_day), f(db.p_two_wo_day))],
            ["окно d ≥ 2020-08-03 (n = %d): d̄ / p двуст. (справочно)" % db.n_active, "%s / %s" % (abs_(db.dbar_active), f(db.p_two_active))],
            ["тождества: d̄ − (e_A − e_S), d̄ − (b_dir − b_dist), Σ периодов − d̄", "%.1e, %.1e, %.1e" % (db.gap_eA_eS, db.gap_dir_dist, db.gap_periods)]])
    p = y[(y["split"] == "dbase") & (y["kind"] == "period")]
    yr = tab(["период"] + list(p["period"]), [["c_p = Σ d_t / n"] + [abs_(v) for v in p["contrib_abs"]]])
    return ("d_t = (l_S1cA − l_U1n) − (l_S1c − l_S2n) на 2198 датах; d̄ — в абсолютных единицах QLIKE, не процент и не разность Δ %. Двусторонний тест: знак e_A заранее не известен. "
            "Диагностика, не критерий, вне семейства.\n\n" + t + "\n" + dbase_text(db) + "\n\nВклады лет в d̄ (Σ c_p = d̄):\n\n" + yr)


def levels(m: pd.DataFrame, db: pd.Series, w5: float) -> str:
    R = m.set_index("hypothesis")
    h = m[m["series"] == "W11-S1cA"]
    u = R.loc["H-Z:U1n"]
    mark = ("QLIKE W11-S1cA %s < W9-U1n %s — численно лучше ориентира" % (f(u.qlike_h, "%.6f"), f(u.qlike_b, "%.6f")) if u.qlike_h < u.qlike_b else
            "QLIKE W11-S1cA %s ≥ W9-U1n %s — численно не лучше ориентира" % (f(u.qlike_h, "%.6f"), f(u.qlike_b, "%.6f")))
    rec = ("не лучше W5-P2 (%s): рекордом не называется" % f(w5, "%.6f")) if u.qlike_h >= w5 else "численно лучше W5-P2 (%s) — справочно" % f(w5, "%.6f")
    out = "**1. Численное улучшение** (только знак Δ; W11-S1cA против каждой базы; проценты разных строк не складываются):\n\n" + tab(
        ["база", "Δ", "знак"], [[r.base, pct(r.delta_pct), "лучше" if r.delta_pct < 0 else "не лучше"] for r in h.itertuples()]) + "\n"
    out += mark + "; W9-U1n остаётся неизменным исследовательским ориентиром при любом исходе, смена ориентира не утверждается; W11-S1cA %s.\n\n" % rec
    a, e, c = u, R.loc["H-Z:eff-S"], R.loc["H-Z1"]
    s2 = ("прямое обучение над W1-A численно полезнее распределительного (по знаку Δ; p DM %s %s 0,05)" % (f(a.p_dm), "<" if a.p_dm < 0.05 else "≥") if a.delta_pct < 0 else
          "прямое обучение над W1-A пользы против распределительного не показало")
    s2 += "" if c.delta_pct < 0 else "; оговорка: выигрыш не связан с актуальностью состояния дня (контроль сдвигом 252 не хуже)"
    out += "**2. Добавочная польза способа обучения** (Δ разных строк не вычитаются): над W1-A (H-Z:U1n) %s; над S-RCK (H-Z:eff-S) %s; контроль H-Z1 (против сдвига 252) %s; " % (
        pct(a.delta_pct), pct(e.delta_pct), pct(c.delta_pct))
    out += "зависимость от основы — только по D-base: d̄ = %s, p двуст. %s. Вывод: %s.\n\n" % (abs_(db.dbar), f(db.p_two), s2)
    nom = [[r.hypothesis, pct(r.delta_pct), f(r.p_dm), f(r.p_dm_lag5), f(r.p_boot), "да" if r.nominal else "нет"] for r in m[m["block"].isin(("main", "main-ref", "family"))].itertuples()]
    nom.append(["D-base (двуст.)", abs_(db.dbar) + " (абс.)", f(db.p_two), f(db.p_two_lag5), f(db.p_boot_two), "да" if db.p_two < 0.05 else "нет"])
    out += "**3. Номинальная значимость** (исходные p без поправки; DM односторонний, NW лаг 8, лаг 5 справочно; бутстрап B 10 000, блок 20, seed 0; D-base — двусторонние):\n\n" + tab(
        ["строка", "Δ", "p DM", "p DM лаг 5", "p бутстрапа", "номинально"], nom) + "\n"
    ver = ["- %s: %s" % (r.hypothesis, r.verdict) for r in m[m["block"].isin(("main", "main-ref", "family"))].itertuples()]
    ver.append("- D-base: Бонферрони N = %d, p = %s; статуса «подтверждено» нет" % (db.n_holm, f(db.p_bonf_N)))
    return out + "**4. Подтверждение после поиска** (p Холма N и p SPA — в таблицах разд. 2–3; Бонферрони N — справочным, H-Z:eff-S и D-base):\n\n" + "\n".join(ver) + "\n\n" + \
        "**5. Независимая проверка на новых данных** — не проводилась (возможна только на датах после 2026-11-10).\n"


def diag(m: pd.DataFrame, y: pd.DataFrame) -> str:
    r1 = [[r.hypothesis, pct(r.delta_pct), "%+.4f п. п." % r.c_day_20220224, pct(r.delta_wo_day), pct(r.delta_2197), f(r.p_dm_2197), "да — Δ < 0, на 2197 датах Δ ≥ 0" if r.on_day else "нет"] for r in m.itertuples()]
    out = "### 24.02.2022 (строка 1046 D_M)\n\n" + tab(["строка", "Δ (2198)", "вклад дня c", "Δ − c", "Δ на 2197", "p DM на 2197", "держится на 24.02.2022"], r1)
    p = y[y["split"] == "row"]
    per = list(dict.fromkeys(p[p["kind"] == "period"]["period"]))
    rows = [[h] + [f(g.set_index("period")["contrib_pct"].get(k), "%+.3f") for k in per] + [f(g["sum_gap"].max(), "%.1e")] for h, g in p[p["kind"] == "period"].groupby("hypothesis", sort=False)]
    out += "\n### Годы: вклады c_p в Δ (п. п.), Σ c_p = Δ\n\n" + tab(["строка"] + per + ["max Σ − Δ"], rows)
    hv = [[h] + [pct(g.set_index("period")["delta_pct"].get(k)) for k in ("h1_2018-2021", "h2_2022-2026")] + [f(g.set_index("period")["p_dm"].get(k)) for k in ("h1_2018-2021", "h2_2022-2026")]
          for h, g in p[p["kind"] == "half"].groupby("hypothesis", sort=False)]
    return out + "\nПоловины (Δ внутри периода в своей базе; p DM периода, лаг по n периода):\n\n" + tab(["строка", "Δ h1 2018–2021", "Δ h2 2022–2026", "p DM h1", "p DM h2"], hv)


def coef(co: pd.DataFrame) -> str:
    s = co[co["split"] == "summary"]
    t = tab(["коэф.", "среднее S1cA", "среднее U1n", "sd S1cA", "sd U1n", "среднее разности", "sd разности", "max ∣разности∣", "корреляция (по месяцам)", "доля одного знака"],
            [[r.coef, f(r.mean_h, "%+.4f"), f(r.mean_b, "%+.4f"), f(r.sd_h, "%.4f"), f(r.sd_b, "%.4f"), f(r.mean_diff, "%+.4f"), f(r.sd_diff, "%.4f"), f(r.max_abs_diff, "%.4f"), f(r.corr, "%.3f"),
              f(r.same_sign, "%.3f")] for r in s.itertuples()])
    mo = co[co["split"] == "month"]
    p0 = "У U1n (справочно, без разностей): среднее p0 %s, среднее k + p0 %s; у S1cA p0 = 0, k + p0 = k." % (f(mo["p0_b"].mean(), "%+.4f"), f((mo["k_b"] + mo["p0_b"]).mean(), "%+.4f"))
    ft = co[co["split"] == "fit"]
    fit = "; ".join("%s: %s" % (r.coef, f(r.months, "%d") if pd.notna(r.months) else f(r.mean_h, "%.2e")) for r in ft.itertuples())
    return ("Единица — активный месяц (%d месяцев с 2020-08-03; значения постоянны внутри месяца, иначе отказ записи). p1…p6 — наклоны (S1cA — β̂, U1n — b̂ W8-U1), k — уровень −m_T; p0 не сравнивается "
            "(у S1cA p0 ≡ 0, проверено; у U1n — свободный член гребня, сокращаемый нормировкой). Месяц 2020-08: p1…p6 и k S1cA = W8-S1c побитно (проверено). Описание, без p-значений; по месяцам — `W11_COEF.csv`.\n\n"
            % int(s["months"].iloc[0]) + t + "\n" + p0 + "\nS1cA, справочно (%s).\n" % fit)


def render(T: dict, ctx: dict) -> str:  # xtask: длинная — шаблон отчёта: склейка разделов без логики
    m, y, db, co = T["m"], T["y"], T["db"].iloc[0], T["co"]
    head = ("# W11 — итоговые таблицы волны, роль M (Ж-290 п. 6; план `W11_STAT_PLAN.md` разд. 3, 4, 7, 8)\n\nСтатус выходов: **%s**.\n\nDEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, после просмотра W8–W10; "
            "не независимое подтверждение. Исследовательское продолжение: клетка «W1-A × прямое обучение» названа владельцем, когда знак эффекта над S-RCK был известен. Метрика — обычная QLIKE (среднее дневных потерь, "
            "без обрезки) на всех 2198 общих датах, включая 24.02.2022; Δ в %% QLIKE базы, минус — ряд лучше. N Холма = %d (n_wide %d) из ключа `S.W11.Z.registered`. %s. Все числа ниже — из `W11_MAIN.csv`, "
            "`W11_YEARS.csv`, `W11_DBASE.csv`, `W11_COEF.csv`.\n\n" % (ctx["status"], ctx["N"], ctx["nw"], ctx["note"]))
    s1 = "## 1. Условия\n\nРяд W11-S1cA — процедура W8-S1c над основой W1-A; четыре клетки «основа × способ обучения»: S-RCK × распределительное = W8-S2n, S-RCK × прямое = W8-S1c, W1-A × распределительное = W9-U1n, W1-A × прямое = W11-S1cA. Клетки сформированы последовательно после просмотра; «способ обучения» — пакет (потеря, уровень внутри цели, невыпуклая оптимизация со стартами); единицы штрафа совпадают только в опорной точке; на 649 ранних датах все четыре = S-RCK побитно. Проценты не складываются.\n\n"
    s2 = ("## 2. Основной блок (вне оценщика; Холм N построчно; p SPA — блок из одной строки; H-Z:eff-S — строка модуля по сохранённым рядам, без SPA)\n\n" + main_table(m, ("main", "main-ref")) +
          "\nСтроки равны справочным строкам `Z/EVAL_STATS.csv` (12 значащих цифр), H-Z:eff-S — `W8/S/EVAL_TABLE.csv`: столбец `ident` в `W11_MAIN.csv`.\n\n")
    s3 = "## 3. Семейство оценщика и справочные строки\n\nСемейство (Холм N и Холм волны m = 2 — оценщика):\n\n" + main_table(m, ("family",)) + "\nСправочные (Бонферрони N, без SPA и вердикта «подтверждено»):\n\n" + main_table(m, ("ref",)) + "\n"
    s4 = "## 4. D-base: разность эффектов способа обучения между основами\n\n" + dbase_section(db, y) + "\n## 5. Пять уровней (Ж-290 п. 6), раздельно\n\n" + levels(m, db, ctx["w5"])
    s6 = "\n## 6. Диагностики (справочно, без поправки, не критерий; вердикты — только по 2198 датам)\n\n" + diag(m, y) + "\n## 7. Коэффициенты W11-S1cA и W9-U1n по месяцам\n\n" + coef(co)
    s8 = ("\n## 8. Самопроверки и ограничения\n\n" + "".join("- %s\n" % x for x in ctx["notes"]) + "- S-RCK и W1-A не заменяются; победитель не называется; модель по p не выбирается; проценты разных строк не складываются.\n"
          "- Срезы и годы выбраны после просмотра; под них ничего не настраивается. Внешние проверки (`wz_walk --check`, `w1_reg --check`, `w1_eval --check`) модуль не вызывает.\n")
    return head + s1 + s2 + s3 + s4 + s6 + s8
