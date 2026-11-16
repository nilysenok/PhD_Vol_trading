"""W8_X: отчёт, разделы 4–9 (вклад 24.02.2022, 2023–2025, диагностики команд S / T / U, рекорд, оговорки) — только из таблиц; чистые функции, ничего не пишут."""
from __future__ import annotations

import pandas as pd

from models_v2.s18 import w6dx_doc as W
from models_v2.s18 import w8x_cfg as G

f, md = W.f, W.md


def nm(r) -> str:
    return "%s против %s" % (r.series, r.base)


def esc(s) -> str:
    """Вертикальная черта в идентификаторах строк (`H-S:A|B`) ломает таблицу Markdown."""
    return str(s).replace("|", "\\|")


def _day(t: pd.DataFrame) -> str:
    g = t[t["kind"].isin(["main", "family"])]
    head = ["строка", "ряд против базы", "Δ %", "вклад 24.02.2022, п. п.", "Δ − вклад, %", "Δ на 2197 датах, %", "p DM на 2197"]
    s = md(head, [[esc(r.hypothesis), nm(r), f(r.delta_pct, 3), f(r.c_day_20220224, 3), f(r.delta_minus_c, 3), f(r.delta_wo_day, 3), f(r.p_dm_wo_day, 4)] for r in g.itertuples()])
    held = t[(t["delta_pct"] < 0) & (t["delta_minus_c"] >= 0) & t["kind"].isin(["main", "family", "reference"])]
    return s + "\n«Держится на 24.02.2022» (Δ < 0 и Δ − вклад ≥ 0): %s. Вердикт и статус это не меняет; «Δ на 2197 датах» — чувствительность, не критерий. Справочные строки — `W8_MAIN.csv`.\n" % (
        "; ".join("%s (%s)" % (r.hypothesis, nm(r)) for r in held.itertuples()) if len(held) else "нет")


def _years(t: pd.DataFrame) -> str:
    g = t[t["c_2023_2025"].notna()]
    head = ["строка", "ряд против базы", "Δ %", "вклад 2023–2025, п. п.", "вклад остальных, п. п.", "Δ 2023–2025, %", "p DM", "Δ остальных, %", "p DM"]
    s = md(head, [[esc(r.hypothesis), nm(r), f(r.delta_pct, 3), f(r.c_2023_2025, 3), f(r.c_rest, 3), f(r.delta_2023_2025, 3), f(r.p_dm_2023_2025, 4), f(r.delta_rest, 3), f(r.p_dm_rest, 4)] for r in g.itertuples()])
    ln = []
    for r in g.itertuples():
        w = ("вклад 2023–2025 отрицателен — ряд лучше базы на этих годах%s; цена на остальных участках: вклад %s п. п. (Δ остальных %s %%)" % (
            " («вред уровня в 2023–2025 уменьшился» — только рядом с ценой на остальных участках)" if r.hypothesis == "H-S:lvl" else "", f(r.c_rest, 3), f(r.delta_rest, 3))
             if r.c_2023_2025 < 0 else "вклад 2023–2025 не отрицателен (%s п. п.) — улучшения на этих годах не показано; вклад остальных %s п. п." % (f(r.c_2023_2025, 3), f(r.c_rest, 3)))
        ln.append("- %s (%s): %s." % (r.hypothesis, nm(r), w))
    return s + "\nПод годы ничего не выбиралось; диагностика, без поправки, не критерий. Таблица всех периодов — `W8_YEARS.csv`.\n\n" + "\n".join(ln) + "\n"


def _s(d: pd.DataFrame) -> str:
    g = d[d["team"] == "S"].groupby("series", sort=False)
    head = ["ряд", "активных месяцев", "max abs(mean_T A − 1)", "обрезанных строк T", "mean_T ln A", "mean ln A на месяце прогноза", "mean A на месяце прогноза"]
    rows = [[k, len(x), "%.1e" % x["dA_T"].abs().max(), int(x["nclip_T"].sum()), "[%s; %s]" % (f(x["mlnA_T"].min(), 4), f(x["mlnA_T"].max(), 4)),
             "[%s; %s]" % (f(x["mlnA_R"].min(), 4), f(x["mlnA_R"].max(), 4)), "[%s; %s]" % (f(x["mA_R"].min(), 4), f(x["mA_R"].max(), 4))] for k, x in g]
    return ("**S.** Проверка: свойство mean_T A = 1 (1e-12) и 0 обрезанных строк T выполнены на каждом активном месяце (при нарушении запись отказана); записанные ряды = повторный walk побитно. На месяце прогноза среднее не обязано быть 1 — диагностика:\n\n"
            + md(head, rows) + "\nНеспособность исправлять постоянное смещение базы — свойство ограничения (допуск S, мир смещения), не провал и не вывод по D_M.\n")


def _t(d: pd.DataFrame, cz: float) -> str:
    g = d[d["team"] == "T"]
    share = float((g["c_near_zero"] == "да").mean())
    q = g["c"].abs().quantile([0.25, 0.5, 0.75])
    c = g["cos_prev"].dropna().quantile([0.25, 0.5, 0.75])
    s = ("**T.** Активных месяцев %d; доля месяцев с |c| < %s (описательный порог): %s %%; квантили |c| (25/50/75 %%): %s; |cos| между v соседних месяцев (25/50/75 %%): %s. " % (
        len(g), f(cz, 3), f(100 * share, 1), " / ".join(f(v, 4) for v in q), " / ".join(f(v, 3) for v in c)))
    return s + ("Форма ранга 1 вырождена в большинстве месяцев — направление v не интерпретируется." if share > 0.5 else "Месяцев с c ≈ 0 не большинство; направление v при c ≈ 0 не интерпретируется как восстановленное.") + "\n"


def _u(c: pd.DataFrame) -> str:
    head = ["раздел", "ряд", "база", "QLIKE ряда", "QLIKE базы", "Δ %", "p DM", "p скорр.", "N", "источник"]
    rows = [[r.section, r.series, "—" if pd.isna(r.base) else r.base, f(r.qlike_h, 6), f(r.qlike_b, 6), f(r.delta_pct, 3), f(r.p_dm, 4), f(r.p_holm_N, 4), "—" if pd.isna(r.n_holm) else int(r.n_holm),
             "—" if pd.isna(r.source) else esc(r.source)] for r in c.itertuples()]
    return ("**U.** Четыре клетки (S-RCK, W1-A, W6-Q2, W8-U1); каждое сравнение — в своей базе. «prior» — прежние результаты выпиской (источник, sha — в `W8_CELLS.csv`, прежний N), не пересчёт и не новые испытания. "
            "Взаимодействие и разность Δ не считаются (проценты не складываются).\n\n" + md(head, rows))


def _verdicts(t: pd.DataFrame) -> str:
    out = []
    for x in ("S", "U", "T"):
        r2, r3 = [t[(t["team"] == x) & (t["hypothesis"] == "H-%s%s" % (x, k))].iloc[0] for k in ("K2", "K3")]
        lv = [a for a in (0.01, 0.05, 0.10) if r2.delta_pct < 0 and r3.delta_pct < 0 and r2.p_dm < a and r3.p_dm < a]
        out.append("- %s: XGBoost Δ %s %% (p DM %s, p скорр. %s), LightGBM Δ %s %% (p DM %s, p скорр. %s); номинально лучше обоих %s." % (
            x, f(r2.delta_pct, 2), f(r2.p_dm, 4), f(r2.p_holm_N, 4), f(r3.delta_pct, 2), f(r3.p_dm, 4), f(r3.p_holm_N, 4),
            "на уровне %s %% (оба p DM < %s; уровень исходных p)" % (f(100 * lv[0], 0), f(lv[0], 2)) if lv else "не показано на уровне 10 %%"))
    return "\n".join(out) + "\n"


def _record(t: pd.DataFrame) -> str:
    out = []
    for r in t[t["kind"] == "record"].itertuples():
        w = ("численно лучше базы" if r.delta_pct < 0 else "численно не лучше базы — рекордом не называется")
        out.append("- %s: Δ = %s %%, p DM %s (справочно, без поправки) — %s." % (nm(r), f(r.delta_pct, 3), f(r.p_dm, 4), w))
    return "\n".join(out) + "\n"


def _t_cross(t: pd.DataFrame) -> str:
    a, b = [t[(t["team"] == "T") & (t["hypothesis"] == h)].iloc[0] for h in ("H-T1", "H-T:Q2")]
    ok = a.delta_pct < 0 and b.delta_pct < 0
    return ("«Перекрёстные члены полезны» — только по H-T1 вместе с H-T:Q2: H-T1 Δ = %s %% (p DM %s), H-T:Q2 Δ = %s %% (p DM %s) — %s.\n" % (
        f(a.delta_pct, 3), f(a.p_dm, 4), f(b.delta_pct, 3), f(b.p_dm, 4),
        "оба Δ < 0 (основание говорить о пользе; подтверждение после поиска — по вердикту строк выше)" if ok else "не показано (оба Δ < 0 не выполнено)"))


def render2(tabs: dict) -> list:
    t = tabs["W8_MAIN"]
    return ["## 4. Вклад 24.02.2022 по каждой строке (`W8_MAIN.csv`)\n", _day(t), "## 5. 2023–2025 и остальные участки (Ж-284 п. 5)\n", _years(t),
            "## 6. Диагностики команд (описание, вне семейства, без поправки)\n", _s(tabs["W8_DX"]), _t(tabs["W8_DX"], G.CZERO), _t_cross(t), _u(tabs["W8_CELLS"]),
            "## 7. Главная цель на 10 % (XGBoost и LightGBM, три раздельных вывода)\n", _verdicts(t), "## 8. Рекорд (справочно)\n",
            "«Рекорд» — только по ряду, численно лучшему W5-P2; Δ к W5-P2 и W6-Q1 — из таблицы:\n\n" + _record(t),
            "## 9. Оговорки\n", "Числа получены на изученной истории; таблицы — `W8_MAIN.csv`, `W8_CELLS.csv`, `W8_YEARS.csv`, `W8_DIST.csv`, `W8_DX.csv`. Победитель волны не называется, модель по p не выбирается; «A + поправка лучше S-RCK + Q2» — только по строке `ref|W8-U1|W6-Q2` (Бонферрони).\n"]
