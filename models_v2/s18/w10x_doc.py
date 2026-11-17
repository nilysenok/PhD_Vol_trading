"""W10, роль M: `W10_REPORT.md` — числа только из таблиц `W10_MAIN.csv` и `W10_YEARS.csv` (те же DataFrame, что пишутся в CSV), текст — шаблон. Пять уровней Ж-289 п. 8 — раздельно, разд. 7 плана.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, после просмотра W9 и W9_DX; не независимое подтверждение."""
from __future__ import annotations

import numpy as np
import pandas as pd


def f(x, fmt: str = "%.4g") -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else fmt % x


def pct(x) -> str:
    return f(x, "%+.3f %%")


def tab(head: list, rows: list) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c).replace("|", "∣") for c in r) + " |" for r in rows]) + "\n"


def main_table(m: pd.DataFrame, blocks: tuple) -> str:
    rows = [[r.hypothesis, "%s против %s" % (r.series, r.base), f(r.qlike_h, "%.6f"), f(r.qlike_b, "%.6f"), pct(r.delta_pct), "[%s; %s]" % (pct(r.lo90), pct(r.hi90)), f(r.p_dm), f(r.p_boot),
             f(r.p_spa_c), f(r.p_adj), f(r.p_holm_wave), r.adj] for r in m[m["block"].isin(blocks)].itertuples()]
    return tab(["строка", "ряд против базы", "QLIKE ряда", "QLIKE базы", "Δ", "90 % интервал", "p DM (исх.)", "p бутстрапа", "p SPA", "p скорр.", "p Холма волны (m = 2)", "поправка"], rows)


def levels(m: pd.DataFrame) -> str:
    R = m.set_index("hypothesis")
    y1 = m[m["series"] == "W10-Y1"]
    rows = [[r.base, pct(r.delta_pct), "лучше" if r.delta_pct < 0 else "не лучше"] for r in y1.itertuples()]
    u = R.loc["H-Y:U1n"]
    mark = "QLIKE W10-Y1 %s < W9-U1n %s — новый численный ориентир" % (f(u.qlike_h, "%.6f"), f(u.qlike_b, "%.6f")) if u.qlike_h < u.qlike_b else \
        "QLIKE W10-Y1 %s ≥ W9-U1n %s — нового численного ориентира нет" % (f(u.qlike_h, "%.6f"), f(u.qlike_b, "%.6f"))
    a, q, c = R.loc["H-Y1"], R.loc["H-Y:Q-L"], R.loc["H-Y1c1"]
    s2 = ("сплайн лучше и линейной, и квадратичной формы" if a.delta_pct < 0 and u.delta_pct < 0 else
          "нелинейная часть полезна относительно линейной, но не лучше квадратов" if a.delta_pct < 0 else "нелинейная часть сплайна пользы не показала")
    s2 += ("" if c.delta_pct < 0 else "; оговорка: выигрыш не связан с актуальностью состояния дня (контроль сдвигом 252 не хуже)")
    out = "**1. Численное улучшение** (только знак Δ; QLIKE W10-Y1 против каждой базы; проценты разных строк не складываются):\n\n" + tab(["база", "Δ", "знак"], rows) + "\n" + mark + ".\n\n"
    out += "**2. Добавочная польза механизма** (Δ разных строк не вычитаются): H-Y1 (сплайн против линейной) %s; H-Y:U1n (сплайн против квадратов) %s; справочно H-Y:Q-L (квадраты против линейной) %s; " % (
        pct(a.delta_pct), pct(u.delta_pct), pct(q.delta_pct))
    out += "контроль H-Y1c1 (против сдвига 252) %s. Вывод: %s.\n\n" % (pct(c.delta_pct), s2)
    nom = [[r.hypothesis, pct(r.delta_pct), f(r.p_dm), f(r.p_dm_lag5), f(r.p_boot), "да" if r.nominal else "нет"] for r in m[m["block"].isin(("main", "family", "ref-extra"))].itertuples()]
    out += "**3. Номинальная значимость** (исходные p, без поправки; DM односторонний, NW лаг 8, лаг 5 справочно; бутстрап B 10 000, блок 20, seed 0):\n\n" + tab(["строка", "Δ", "p DM", "p DM лаг 5", "p бутстрапа", "номинально"], nom) + "\n"
    ver = ["- %s: %s" % (r.hypothesis, r.verdict) for r in m[m["block"].isin(("main", "family"))].itertuples()]
    return out + "**4. Подтверждение после поиска** (p Холма N и p SPA — в таблицах разд. 2–3; Бонферрони N — справочным):\n\n" + "\n".join(ver) + "\n\n" + \
        "**5. Независимая проверка на новых данных** — не проводилась (возможна только на датах после 2026-11-10).\n"


def diag(m: pd.DataFrame, y: pd.DataFrame) -> str:
    d = m[m["c_day_20220224"].notna()]
    r1 = [[r.hypothesis, pct(r.delta_pct), "%+.4f п. п." % r.c_day_20220224, pct(r.delta_wo_day), pct(r.delta_2197), f(r.p_dm_2197), "да — Δ < 0, на 2197 датах Δ ≥ 0" if r.on_day else "нет"] for r in d.itertuples()]
    out = "### 24.02.2022 (строка 1046 D_M)\n\n" + tab(["строка", "Δ (2198)", "вклад дня c", "Δ − c", "Δ на 2197", "p DM на 2197", "держится на 24.02.2022"], r1)
    p = y[y["split"] == "period"]
    per = list(dict.fromkeys(p[p["kind"] == "period"]["period"]))
    rows = [[h] + [f(g.set_index("period")["contrib_pct"].get(k), "%+.3f") for k in per] + [f(g["sum_gap"].max(), "%.1e")] for h, g in p[p["kind"] == "period"].groupby("hypothesis", sort=False)]
    out += "\n### Годы: вклады c_p в Δ (п. п.), Σ c_p = Δ\n\n" + tab(["строка"] + [k for k in per] + ["max Σ − Δ"], rows)
    hv = [[h] + [pct(g.set_index("period")["delta_pct"].get(k)) for k in ("h1_2018-2021", "h2_2022-2026")] + [f(g.set_index("period")["p_dm"].get(k)) for k in ("h1_2018-2021", "h2_2022-2026")] for h, g in p[p["kind"] == "half"].groupby("hypothesis", sort=False)]
    out += "\nПоловины (Δ внутри периода в своей базе; p DM периода, лаг по n периода):\n\n" + tab(["строка", "Δ h1 2018–2021", "Δ h2 2022–2026", "p DM h1", "p DM h2"], hv)
    r3 = [[r.hypothesis, f(r.share_top1, "%.3f"), f(r.share_top5, "%.3f"), f(r.share_top3m, "%.3f"), r.months_top3, pct(r.delta_wo_top1), pct(r.delta_wo_top5)] for r in d.itertuples()]
    out += "\n### Концентрация выигрыша (g_t = l_b − l_h; k₁ = 22, k₅ = 110 лучших дат; доля > 1 — без этих дат ряд хуже базы)\n\n" + tab(["строка", "доля топ-1 %", "доля топ-5 %", "доля топ-3 месяцев", "месяцы", "Δ без топ-1 %", "Δ без топ-5 %"], r3)
    g = y[y["split"] == "rv_pit"]
    r4 = []
    for h, x in g.groupby("hypothesis", sort=False):
        x = x.set_index("period")
        r4.append([h, f(x.at["hi", "share_dates"], "%.3f"), pct(x.at["hi", "delta_pct"]), f(x.at["hi", "contrib_pct"], "%+.3f"), f(x.at["mid", "contrib_pct"], "%+.3f"), f(x.at["lo", "share_dates"], "%.3f"),
                   pct(x.at["lo", "delta_pct"]), f(x.at["lo", "contrib_pct"], "%+.3f"), f(x.at["na", "contrib_pct"], "%+.3f"), f(x["sum_gap"].max(), "%.1e")])
    return out + "\n### Цена ошибок (группы по реализованной RV даты против PIT-порогов 90/10 по закрытым парам; только описание — принадлежность к группе известна после RV)\n\n" + \
        tab(["строка", "доля hi", "Δ_g hi", "c hi", "c mid", "доля lo", "Δ_g lo", "c lo", "c na (< 252 пар)", "max Σ c_g − Δ"], r4)


def render(m: pd.DataFrame, y: pd.DataFrame, ctx: dict) -> str:
    head = ("# W10 — итоговые таблицы волны, роль M (Ж-289; план `W10_STAT_PLAN.md` разд. 3, 4, 7, 8)\n\nСтатус выходов: **%s**. DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, после просмотра W9 и W9_DX; "
            "не независимое подтверждение. Метрика — обычная QLIKE (среднее дневных потерь, без обрезки) на всех 2198 общих датах, включая 24.02.2022; Δ в %% QLIKE базы, минус — ряд лучше. N Холма = %d (n_wide %d) "
            "из ключа `S.W10.Y.registered`. %s. Все числа ниже — из `W10_MAIN.csv` и `W10_YEARS.csv`.\n\n" % (ctx["status"], ctx["N"], ctx["nw"], ctx["note"]))
    s2 = "## 2. Основной блок (вне оценщика; Холм N построчно; p SPA — блок из одной строки)\n\n" + main_table(m, ("main",)) + "\nСтроки равны справочным строкам `Y/EVAL_STATS.csv` (12 значащих цифр): столбец `ident` в `W10_MAIN.csv`.\n\n"
    s3 = "## 3. Семейство оценщика, справочные строки и H-Y:Q-L\n\nСемейство (Холм N и Холм волны m = 2 — оценщика; техническая строка `H-Y:W10-Y1e|W10-Y1` не гипотеза и не выводится):\n\n" + main_table(m, ("family",)) + \
        "\nСправочные (Бонферрони N, без SPA и вердикта «подтверждено»; H-Y:Q-L = W9-U1n против W10-Y1l):\n\n" + main_table(m, ("ref", "ref-extra")) + "\n"
    s4 = "## 4. Пять уровней (Ж-289 п. 8), раздельно\n\n" + levels(m) + "\n## 5. Диагностики (справочно, без поправки, не критерий; вердикты — только по 2198 датам)\n\n" + diag(m, y)
    s6 = ("\n## 6. Самопроверки и ограничения\n\n" + "".join("- %s\n" % x for x in ctx["notes"]) + "- S-RCK и W1-A не заменяются; победитель не называется; модель по p не выбирается; проценты разных строк не складываются; "
          "W10-Y1 не сочетается с процедурой пилота Б.\n- Срезы и годы выбраны после просмотра; под них ничего не настраивается.\n")
    return head + "## 1. Условия\n\nРяд W10-Y1 (натуральный кубический сплайн по каждому z̃_j вместо z̃_j², равные edf с U1; оператор S) против сохранённых каналов; ряды W1–W9 только читаются.\n\n" + s2 + s3 + s4 + s6
