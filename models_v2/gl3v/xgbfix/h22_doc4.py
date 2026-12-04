"""Лист H22: разделы 10 (П8, вклад дат) и 11 (отступления) USTOJCHIVOST_H22.md. Числа — только из csv каталога листа."""
from __future__ import annotations

import pandas as pd

from .h22_doc import f, md_table, pc
from .h22_doc5 import needed_text

NOTE = "дополнение 04.12 по замечанию проверяющего, на вердикт не влияет"


def _item(T: dict, name: str):
    s = T["P8_SVODKA"]
    return s.loc[s["item"] == name, "value"].iloc[0]


def _tp(r) -> str:
    a, b = str(r["tplus"])[:10], str(r["tplus_max"])[:10]
    return a if a == b else f"{a} … {b}"


def p8_section(T: dict) -> list:
    n, m = int(float(_item(T, "n_dates"))), float(_item(T, "m17"))
    k = {p: int(float(_item(T, f"dates_to_{p}"))) for p in (50, 80)}
    top = T["P8_TOP10"]
    trows = [[r["rank"], r["date"], _tp(r), f(r["contrib"]), pc(r["share"]), pc(r["cum_share"]), f"{r['n_above_median']} из {r['n_tickers']}"] for _, r in top.iterrows()]
    mon = T["P8_MESYACY"]
    mrows = [[r["set"], r["month"], int(r["n_dates"]), f(r["contrib"]), pc(r["share"])] for _, r in mon.iterrows()]
    wo = T["P8_BEZ_DAT"]
    wrows = [[r["k"], f(r["m17_without"]), pc(r["change_pct"] / 100), r["removed"] if isinstance(r["removed"], str) else "—"] for _, r in wo.iterrows()]
    bt = T["P8_BUTSTRAP_DATA"]
    brows = [[r["group"], r["n"], pc(r["prob"]), pc(r["share_ge_cond"]), pc(r["share_of_all_ge"])] for _, r in bt.iterrows()]
    b0 = bt.iloc[0]
    return [f"## 10. П8. Вклад дат прогноза в М17 ({NOTE})", "",
            f"Описательная таблица, добавлена после счёта по замечанию независимого проверяющего (`proverki/VERIFY_H22.md`, п. 3 и замечание 1); порога нет, в вердикт не входит. "
            f"Вклад строки (дата, бумага) = потеря / (n_i · 17), n_i — число строк бумаги в окне; сумма вкладов по всем датам = М17 ({f(m)}). Окно — full основное, {n} дат прогноза. "
            f"Дата цели t⁺ — дата строки той же бумаги через 22 позиции (у разных бумаг может различаться; тогда показан диапазон).", "",
            f"- **{k[50]} дат из {n}** ({pc(k[50] / n)}) дают 50 % М17; **{k[80]} дат** ({pc(k[80] / n)}) — 80 %.",
            f"- Дата с наибольшим вкладом — {_item(T, 'top_date')}: {f(float(_item(T, 'top_contrib')))} из {f(m)} ({pc(float(_item(T, 'top_share')))} М17).", "",
            "### 10.1. Десять дат с наибольшим вкладом", "",
            *md_table(["место", "дата прогноза", "дата цели t⁺", "вклад в М17 (QLIKE)", "доля М17", "накопленная доля", "бумаг выше своей медианной потери"], trows), "",
            "### 10.2. Распределение по месяцам: десять дат с наибольшим вкладом и даты, набирающие 50 % М17", "",
            *md_table(["набор", "месяц", "дат", "вклад (QLIKE)", "доля М17"], mrows), "",
            "### 10.3. М17 без худших по вкладу дат (строки убраны из таблицы потерь, n_i пересчитаны)", "", *md_table(["убрано дат", "М17", "изменение", "убраны"], wrows), "",
            f"### 10.4. Бутстрап П4 (блок 44, B = {b0['B']}, seed {b0['seed']}, тот же поток выборок): доля выборок с М17* ≥ {f(b0['goal'], 3)} по числу вхождений даты {b0['top_date']} в выборку", "",
            *md_table(["вхождений даты", "выборок", "вероятность", "доля М17* ≥ 1,100 внутри группы", "доля группы среди всех выборок ≥ 1,100"], brows), ""]


def deviations_section(T: dict) -> list:
    r = T["P4_SVERKA_BOOT"].set_index("item")
    p10, p90, inv = r.loc["lam_p10, %"], r.loc["lam_p90, %"], r.loc["n_invalid"]
    mx = r[r.index.str.startswith("max |")].iloc[0]
    sh = r.loc["доля М17* ≥ 1,100"]
    s = T["SVERKA"]
    kc = s[s["id"] == "S1"].iloc[0]
    return ["## 11. Отступления и дополнения после счёта", "",
            "**(а) Расчёт П4 использует части `stat/boot.boot_m17`, а не вызов `boot_m17`.** `PRAVILA.md` §2 называет `boot_m17`; он возвращает только p для D̄ и процентили p10 / p90 величины "
            "Λ* = 100·(М17_a*/М17_b* − 1) — доли выборок с М17* ≥ 1,100 и процентилей 5 / 50 / 95 в нём нет. Поэтому `h22_boot.dates` берёт те же `boot.wide` и `boot.stationary_indices` "
            "(пачки по 500, seed 2811, блок 44) и считает М17* сам. Сверка с прямым вызовом на этом ряде (b ≡ 1, тогда Λ* = 100·(М17* − 1); `P4_SVERKA_BOOT.csv`): "
            f"p10 Λ* (в %): прямой вызов {f(p10['reference'], 6)}, `h22_boot.dates` {f(p10['h22_dates'], 6)}; p90 Λ*: {f(p90['reference'], 6)} и {f(p90['h22_dates'], 6)}; "
            f"нечисловых выборок {inv['reference']:.0f} и {inv['h22_dates']:.0f}; по всем выборкам `boot.resample` (генератор внутри `boot_m17`) расходится с `h22_boot.dates` "
            f"не более чем на {mx['h22_dates']:g} (в процентах Λ*); доля ≥ 1,100: {f(sh['reference'], 6)} и {f(sh['h22_dates'], 6)}. "
            + ("Результат совпадает." if float(r["diff"].abs().max()) == 0 else "Есть расхождение (см. столбец diff)."), "",
            f"**(б) Порог П4 (10 %) записан, когда прежнее число было известно.** `PRAVILA.md` §2 (коммит 322387efc, 04.12 10:57) фиксирует порог 10 % при известном прежнем «38 %» для другой версии (`{kc['version']}`: {f(kc['prior'])}, `SVERKA.csv`, S1). "
            "Формулировка «без просмотра чисел L6» верна (для L6 была известна только точка 1,0550), но порог не слеп к порядку величины: исход П4 для L6 был предсказуем. Порог не менялся. " + needed_text(T), "",
            f"**(в) П8 добавлена после счёта** ({NOTE}); П1–П7 и вердикт при этом не менялись (сверка csv до и после — `GATES.md`, G7). Строка «Справочно» вердикта дополнена окном без выходных сессий и определением выходной сессии (замечание 3 проверяющего).", "",
            p2_text(T), ""]


def p2_text(T: dict) -> str:
    """Отступление (г): порог П2 записан при известном прежнем числе другой версии; числа и источники — из `SVERKA.csv`, `VERDIKT.csv`, `P2_SVODKA.csv`."""
    s, v = T["SVERKA"], T["VERDIKT"]
    q = "М17 full без HYDR"
    old = s[(s["quantity"] == q) & (s["version"] == "T2-FULL") & (s["applies_to"] == "T2-FULL") & s["prior"].notna()].iloc[0]
    new = s[(s["quantity"] == q) & (s["version"] == "UPR8.XG22.L6")].iloc[0]
    thr = float(v[(v["window"] == "osn") & (v["id"] == "П2")].iloc[0]["threshold"])
    sv = T["P2_SVODKA"]
    mx = sv[(sv["version"] == "UPR8.XG22.L6") & (sv["window"] == "osn")].iloc[0]
    rel = "выше" if float(old["prior"]) > thr else "не выше"
    return (f"**(г) Порог П2 (все 17 значений «без бумаги» ≤ {f(thr, 3)}) записан, когда прежнее число было известно.** `PRAVILA.md` §2 (тот же коммит 322387efc, 04.12 10:57, что и порог П4) фиксирует П2 при известном "
            f"прежнем «без HYDR {f(old['prior'])}» для другой версии (`{old['version']}`, h22: источник `{old['source']}`; `SVERKA.csv`, {old['id']}; `docs/plany/xgb/KARTA_VHODOV.md`, раздел D) — это значение {rel} порога {f(thr, 3)}. "
            f"Для L6 прежнего числа нет (`SVERKA.csv`, {new['id']}: без HYDR {f(new['computed'])}); наибольшее из 17 значений у L6 — {f(mx['max'])} ({mx['max_ticker']}, `P2_SVODKA.csv`), "
            f"то есть {'не выше' if float(mx['max']) <= thr else 'выше'} порога. Формулировка «без просмотра чисел L6» этим не отменяется, но порог записан при известном числе другой версии. "
            "Порог не менялся; значения П1–П10 в csv от этого абзаца не зависят и не изменились.")
