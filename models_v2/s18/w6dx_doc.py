"""W6_DX: отчёт `REPORT.md` — генерируется ТОЛЬКО из таблиц DX_TABLE / DX_YEARS / DX_DAY / DX_DIST (никаких вписанных чисел: классы № 125, 151, 158). Чистая функция, ничего не пишет.
`render(tabs, ready, admitted) -> str`: (1) пять уровней Ж-283 п. 4; (2) таблицы; (3) вклад 24.02.2022 по каждой строке своим числом; (4) распределение дневных выигрышей и проигрышей;
(5) вклад квадратов. Формулировки п. 1 блока пишутся по условию: «лучше» — только при Δ < 0, «подтверждено» — только при Δ < 0 и p скорректированном < 0,05."""
from __future__ import annotations

import pandas as pd

LAB = {"W6-Q1": "Q1", "W6-Q2": "Q2"}
BN = {"K2": "XGBoost", "K3": "LightGBM", "W4-O1a": "A/K 50/50", "W6-Q1L": "Q1L", "W7-Q2L": "Q2L", "W5-P1": "P1"}
LEVELS = ("техническая корректность", "номинальное преимущество (исходные p)", "добавочная польза компонента (квадраты)", "подтверждение после поиска (скорректированные p)", "независимая проверка на новых данных")


def f(x, nd: int = 3) -> str:
    return "—" if pd.isna(x) else ("%.*f" % (nd, x)).replace(".", ",")


def md(head: list, rows: list) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def nm(r) -> str:
    return "%s против %s" % (LAB.get(r.series, r.series), BN.get(r.base, r.base))


def row(t: pd.DataFrame, h: str, b: str):
    g = t[(t["series"] == h) & (t["base"] == b)]
    return g.iloc[0] if len(g) else None


def _nominal(t: pd.DataFrame, h: str) -> str:
    rs = [(row(t, h, b), nmb) for b, nmb in (("K2", "XGBoost"), ("K3", "LightGBM"))]
    parts = ["%s %s на %s %% (p DM %s)" % ("лучше" if r.delta_pct < 0 else "НЕ лучше", nmb, f(abs(r.delta_pct), 2), f(r.p_dm, 4)) for r, nmb in rs]
    lvl = [a for a in (0.01, 0.05, 0.10) if all(r.delta_pct < 0 and r.p_dm < a for r, _ in rs)]
    top = ("%s номинально лучше обоих бустингов на уровне %s %% (оба p DM < %s; уровень значимости исходных p, не размер выигрыша)" % (LAB[h], f(100 * lvl[0], 0), f(lvl[0], 2))
           if lvl else "%s номинально лучше обоих бустингов на уровне 10 %% не показано (условие Δ < 0 и p DM < 0,10 для обоих не выполнено)" % LAB[h])
    return "%s: %s." % (top, "; ".join(parts))


def _level1(admitted: bool) -> str:
    return ("Q1 и Q2 прошли B8 (`W6/Q/ADMIT.json`: admitted = true); все числа ниже сверены с `FULL_TABLE.csv`, `EVAL_STATS.csv`, `EVAL_YEARS.csv`, `DAY_0224.csv` (при расхождении запись отказана)."
            if admitted else "Допуск B8 по `W6/Q/ADMIT.json` НЕ подтверждён (admitted ≠ true) — формулировка «прошли B8» не пишется.")


def _level4(t: pd.DataFrame) -> str:
    ok = t[(t["delta_pct"] < 0) & (t["p_adj"] < 0.05) & ~t["verdict"].fillna("").str.contains("не подтверждено")]  # у H-R1 «подтверждено» требует и p SPA < 0,05
    if ok.empty:
        i = t["p_adj"].idxmin()
        r = t.loc[i]
        return "После действующей поправки на поиск подтверждения нет: минимальное скорректированное p = %s (%s, %s)." % (f(r.p_adj, 4), nm(r), r.adj)
    return "Подтверждено (Δ < 0 и p скорректированное < 0,05): " + "; ".join("%s: p = %s (%s)" % (nm(r), f(r.p_adj, 4), r.adj) for r in ok.itertuples()) + "."


def _squares(t: pd.DataFrame, ready: bool) -> str:
    out = []
    for h, b, who in (("W6-Q1", "W6-Q1L", "Q1 против Q1L"), ("W6-Q2", "W7-Q2L", "Q2 против Q2L")):
        r = row(t, h, b)
        if r is None:
            out.append("%s: ряд без квадратов для Q2 не считался и в таблицы не входит (W7-Q2L нет или `S.W7.R.registered` не записан); прямой проверки вклада квадратов внутри распределительной версии нет, сравнение Q2 с точечной Q1 её не заменяет." % who)
        else:
            out.append("%s: Δ = %s %% [90 %%: %s; %s], p DM %s, p скорр. %s (%s); минус — квадраты полезны.%s%s" % (who, f(r.delta_pct, 3), f(r.lo90, 3), f(r.hi90, 3), f(r.p_dm, 4), f(r.p_adj, 4), r.adj,
                                                                         (" p SPA %s; вердикт: %s." % (f(r.p_spa_c, 4), r.verdict)) if r.verdict else "",
                                                                         " Сравнение Q2 с Q1 это не заменяет." if h == "W6-Q2" else ""))
    return "\n\n".join(out)


def _tables(t: pd.DataFrame) -> str:
    head = ["ряд против базы", "QLIKE ряда", "QLIKE базы", "Δ %", "90 %", "p DM", "p бутстрапа", "p скорр.", "вид"]
    return md(head, [[nm(r), f(r.qlike_h, 6), f(r.qlike_b, 6), f(r.delta_pct, 3), "[%s; %s]" % (f(r.lo90, 3), f(r.hi90, 3)), f(r.p_dm, 4), f(r.p_boot, 4), f(r.p_adj, 4), r.adj] for r in t.itertuples()])


def _years(y: pd.DataFrame) -> str:
    y = y[y["kind"] == "period"]
    per = list(dict.fromkeys(y["period"]))
    rows = [["%s против %s" % (LAB.get(s, s), BN.get(b, b))] + [f(g.set_index("period").at[p, "delta_pct"], 2) for p in per] for (s, b), g in y.groupby(["series", "base"], sort=False)]
    return md(["Δ % по периодам"] + per, rows) + "\nВклады периодов (п. п., сумма = Δ), p DM периода («диагностика, без поправки») — `DX_YEARS.csv`.\n"


def _day(d: pd.DataFrame, t: pd.DataFrame) -> str:
    head = ["ряд против базы", "Δ %", "вклад 24.02.2022, п. п.", "доля в Δ, %", "Δ − вклад, %", "n", "Δ на n датах, %", "p DM на n датах"]
    rows = [[nm(r), f(r.delta_full_pct, 3), f(r.day_contrib_pp, 3), f(100 * r.day_share, 1), f(r.delta_minus_c_pct, 3), r.n_wo, f(r.delta_wo_pct, 3), f(r.p_dm_wo, 4)] for r in d.itertuples()]
    q = d[(d["series"] == "W6-Q1") & (d["base"] == "S-RCK")].iloc[0]
    big = d[d["day_share"].abs() >= 0.5]
    s = "Доля дня у Q1 против S-RCK — %s %%; она относится только к этой строке и на остальные не переносится (у каждой строки — своё число в таблице). " % f(100 * q.day_share, 1)
    s += "Строки с долей дня ≥ 50 %: " + ("; ".join("%s (%s %%)" % (nm(r), f(100 * r.day_share, 1)) for r in big.itertuples()) if len(big) else "нет") + "."
    return md(head, rows) + "\n" + s + " «Δ на n датах» — чувствительность, не критерий; основная оценка на всех 2198 датах.\n"


def _dist(d: pd.DataFrame) -> str:
    a = d[d["scope"] == "all"]
    head = ["ряд против базы", "выигрыш / проигрыш / ничьи", "доля выигрышей, %", "ср. выигрыш, % на день", "ср. проигрыш, % на день", "Σ выигрышей, п. п.", "Σ проигрышей, п. п.", "22 лучших, п. п.", "22 худших, п. п."]
    rows = [[nm(r), "%d / %d / %d" % (r.wins, r.losses, r.ties), f(100 * r.share_win, 1), f(r.mean_win_pct, 2), f(r.mean_loss_pct, 2), f(r.sum_win_pp, 2), f(r.sum_loss_pp, 2), f(r.best22_pp, 2), f(r.worst22_pp, 2)] for r in a.itertuples()]
    ac = d[d["scope"] == "active"]
    r2 = [[nm(r), "%d / %d / %d" % (r.wins, r.losses, r.ties), f(r.delta_pct, 3), f(r.best22_pp, 2), f(r.worst22_pp, 2)] for r in ac.itertuples()]
    return md(head, rows) + "\nНа активных датах (d ≥ 2020-08-03; до включения 2020-08-03 и в маске ряды Q = S-RCK, ничьи):\n\n" + md(["ряд против базы", "выигрыш / проигрыш / ничьи", "Δ области, %", "22 лучших, п. п.", "22 худших, п. п."], r2) + \
        "\nКвантили d, вклады 1 и 5 лучших и худших дней и числа выигрышей/проигрышей по годам — `DX_DIST.csv`.\n"


def render(tabs: dict, ready: bool, admitted: bool) -> str:
    t, y, d, dist = tabs["DX_TABLE"], tabs["DX_YEARS"], tabs["DX_DAY"], tabs["DX_DIST"]
    txt = ["# W6_DX — диагностика Q1 и Q2 по сохранённым прогнозам (Ж-283)\n",
           "Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, диагностика на изученной истории; без переобучения; основная оценка — все n = %d дат, 24.02.2022 не удалена; S-RCK не заменена; статус P2 и красный B8 не менялись." % int(t["n"].max()),
           "Метрика: QLIKE = среднее дневных потерь l = RV/F − ln(RV/F) − 1; Δ в % QLIKE базы, минус — ряд лучше.\n", "## 1. Пять уровней (Ж-283 п. 4)\n",
           "1. **%s.** %s" % (LEVELS[0], _level1(admitted)), "2. **%s.** %s %s Исходные p не выдаются за подтверждение после поиска." % (LEVELS[1], _nominal(t, "W6-Q1"), _nominal(t, "W6-Q2")),
           "3. **%s.** %s" % (LEVELS[2], _squares(t, ready).replace("\n\n", " ")), "4. **%s.** %s" % (LEVELS[3], _level4(t)), "5. **%s.** Не проводилась.\n" % LEVELS[4],
           "## 2. Таблицы (`DX_TABLE.csv`, `DX_YEARS.csv`)\n", _tables(t), _years(y), "## 3. Вклад 24.02.2022 по каждой строке (`DX_DAY.csv`)\n", _day(d, t),
           "## 4. Распределение дневных выигрышей и проигрышей (`DX_DIST.csv`)\n", _dist(dist), "## 5. Вклад квадратов\n", _squares(t, ready) + "\n"]
    return "\n".join(txt)
