"""Лист H22, круг 2: разделы 12–14 USTOJCHIVOST_H22.md (П9, П10, цель и даты), строка итога круга 2 и фраза для отступления (б). Числа — только из csv каталога листа."""
from __future__ import annotations

import pandas as pd

from .h22_doc import f, md_table, pc, sci, yn
from .h22_tables import WIN_NAME

NOTE = "дополнение 04.12 (круг 2), записано после счёта, на вердикт по правилам не влияет"
L6, ORIG = "UPR8.XG22.L6", "печатный ряд xgboost_h22_annual"


def reach(x: float, goal: float) -> str:
    """Слово по числам: значение ≤ цели (граница включительно) — «достигнута», иначе «не достигнута»."""
    return "достигнута" if float(x) <= float(goal) else "не достигнута"


def ru_date(iso: str) -> str:
    return pd.Timestamp(iso).strftime("%d.%m.%Y")


def d2(x) -> str:
    return "—" if pd.isna(x) else f"{float(x):.2f} %".replace(".", ",")


def _one(df: pd.DataFrame, **kv) -> pd.Series:
    sel = df
    for k, v in kv.items():
        sel = sel[sel[k] == v]
    return sel.iloc[0]


def _item(df: pd.DataFrame, name: str):
    return df.loc[df["item"] == name, "value"].iloc[0]


def _units(T: dict, spec: str) -> str:
    """Фраза «М17 …, D1 …; в единицах М17 цель …, в единицах D1 — …» — слова выводятся из чисел."""
    p = _one(T["P9_TOCHKA"], spec=spec, window="osn")
    return f"М17 {f(p['m17'])} и D1 {f(p['d1'])}; в единицах М17 цель {reach(p['m17'], p['goal'])}, в единицах D1 — {reach(p['d1'], p['goal'])}"


def summary_lines(T: dict) -> list:
    """Строка итога круга 2 в начале файла: вердикт по правилам, 37,8 %, дата 24.01.2022 и её доля, М17 и D1 при цели, L6 против исходной. Нейтрально, из csv."""
    v = _one(T["VERDIKT"], window="osn", id="ВЕРДИКТ")["rule"]
    share = _one(T["P4_BUTSTRAP"], window="osn", scheme="даты, блок 44 (основная)")["share_ge"]
    s8 = T["P8_SVODKA"]
    top, top_share = _item(s8, "top_date"), float(_item(s8, "top_share"))
    p10, bt = T["P10_SVODKA"], T["P10_BUTSTRAP"]
    goal, d1o = _one(T["P9_TOCHKA"], spec=ORIG, window="osn")[["goal", "d1"]]
    max_share = _one(T["P9_BUTSTRAP"], spec=L6, stat="М17*")["max_share"]
    nb = {r["stat"]: r["share_not_better"] for _, r in bt.iterrows()}
    lead = NOTE[0].upper() + NOTE[1:]
    return [f"**{lead}.** Вердикт по правилам: {v}; доля бутстрап-выборок с М17* ≥ {f(goal, 3)} — {pc(share)} при пороге {pc(max_share)}. "
            f"Дата прогноза {ru_date(top)} даёт {pc(top_share)} М17. Цель {f(goal, 3)} задана относительно печатного D1 исходной спецификации ({f(d1o)}; отношение цели к нему {f(goal / d1o)}). "
            f"`{L6}`: {_units(T, L6)}. Исходная спецификация ({ORIG}): {_units(T, ORIG)}. "
            f"`{L6}` против исходной на общих строках: Δ М17 {d2(_item(p10, 'delta_m17_pct'))}, Δ D1 {d2(_item(p10, 'delta_d1_pct'))} (Δ = 100·(L6 / исходная − 1)); "
            f"доля бутстрап-выборок, где потеря L6 не ниже потери исходной: {pc(nb['М17*'])} (М17*) и {pc(nb['D1*'])} (D1*). Подробности — разделы 12–14.", ""]


def needed_text(T: dict) -> str:
    """Фраза для отступления (б): точка, при которой доля выборок ≥ цели не превышает порога П4, и доля у исходной спецификации."""
    b = T["P9_BUTSTRAP"]
    m, d = _one(b, spec=L6, stat="М17*"), _one(b, spec=L6, stat="D1*")
    o = _one(b, spec=ORIG, stat="М17*")
    return (f"Дополнение круга 2 ({NOTE}): при данной изменчивости (стационарный бутстрап по датам, блок {int(m['block'])}) порог П4 ({pc(m['max_share'])}) достижим только при точке М17 ниже {f(m['needed_point'])} "
            f"(сдвиг всех потерь пропорционально; в единицах D1 — ниже {f(d['needed_point'])}); это на {f(-m['needed_vs_goal_pct'], 1)} % ниже цели {f(m['goal'], 3)}. "
            f"У исходной спецификации (печатный ряд) доля выборок ≥ {f(o['goal'], 3)} равна {pc(o['share_ge'])} при точке {f(o['point'])}: ни исходная спецификация, ни L6 порога П4 не проходят.")


def p9_section(T: dict) -> list:
    t, z, s, sv, b = T["P9_TOCHKA"], T["P9_ZERNA"], T["P9_SREZY"], T["P9_SVODKA"], T["P9_BUTSTRAP"]
    N, goal, d1o = int(_one(t, spec=L6, window="osn")["n_rows"]), float(t["goal"].iloc[0]), float(_one(t, spec=ORIG, window="osn")["d1"])
    rt = [[r["spec"], WIN_NAME[r["window"]], r["n_rows"], f(r["m17"]), f(r["d1"]), yn(r["m17_ok"]), yn(r["d1_ok"])] for _, r in t.iterrows()]
    rz = [[r["seed"], WIN_NAME[r["window"]], f(r["m17"]), f(r["d1"]), yn(r["d1_ok"])] for _, r in z.iterrows()]
    a, o = s[(s["kind"] == "without_ticker") & (s["spec"] == L6)].set_index("key"), s[(s["kind"] == "without_ticker") & (s["spec"] == ORIG)].set_index("key")
    rb = [[k, f(a.loc[k, "m17"]), f(a.loc[k, "d1"]), yn(a.loc[k, "d1"] <= goal), f(o.loc[k, "m17"]), f(o.loc[k, "d1"]), yn(o.loc[k, "d1"] <= goal)] for k in a.sort_values("d1", ascending=False).index]
    ya, yo = s[(s["kind"] == "without_year") & (s["spec"] == L6)].set_index("key"), s[(s["kind"] == "without_year") & (s["spec"] == ORIG)].set_index("key")
    ry = [[f"без {k}", f(ya.loc[k, "m17"]), f(ya.loc[k, "d1"]), f(yo.loc[k, "m17"]), f(yo.loc[k, "d1"])] for k in ya.index]
    rs = [[r["spec"], "без бумаги" if r["kind"] == "without_ticker" else "без года", "М17" if r["quantity"] == "m17" else "D1", f"{int(r['n_ok'])} из {r['n']}" if pd.notna(r["n_ok"]) else "—",
           f"{f(r['min'])} ({r['min_key']})", f"{f(r['max'])} ({r['max_key']})"] for _, r in sv.iterrows()]
    rbt = [[r["spec"], r["stat"], pc(r["share_ge"]), f(r["p05"]), f(r["p50"]), f(r["p95"]), f(r["needed_point"]), d2(r["needed_vs_goal_pct"])] for _, r in b.iterrows()]
    return [f"## 12. П9. Цель в единицах, где она выведена — D1 ({NOTE})", "",
            f"Цель {f(goal, 3)} задана относительно D1 печатного ряда (среднее годовых пул-значений; D1 печатного ряда {f(d1o, 3)}, отношение цели к нему {f(goal / d1o)}; происхождение коэффициента листом не проверялось), "
            f"а условие П1 проверяется в единицах М17 (среднее по бумагам). "
            f"Ниже обе величины для `{L6}` и для печатного ряда исходной спецификации (`moex_volatility/results/final/data/predictions_walkforward/xgboost_h22_annual.parquet`; строки с датой прогноза ≤ 31.12.2025; "
            f"ключи и цель совпали с L6 на всех {N} строках окна). Вердикт по правилам (раздел 1) считается в единицах М17 и не меняется.", "",
            "### 12.1. Точка", "", *md_table(["ряд", "окно", "строк", "М17", "D1", "М17 ≤ 1,100", "D1 ≤ 1,100"], rt), "",
            "### 12.2. Зёрна L6 по отдельности (потери зерна, КЛ0)", "", *md_table(["зерно", "окно", "М17", "D1", "D1 ≤ 1,100"], rz), "",
            "### 12.3. Без каждой бумаги по очереди (по убыванию D1 L6)", "",
            *md_table(["бумага без счёта", "L6: М17", "L6: D1", "L6: D1 ≤ 1,100", "исходная: М17", "исходная: D1", "исходная: D1 ≤ 1,100"], rb), "",
            "### 12.4. Без каждого года (8 лет в строке)", "", *md_table(["год убран", "L6: М17", "L6: D1", "исходная: М17", "исходная: D1"], ry), "",
            "### 12.5. Сводка срезов (порога для лет нет)", "", *md_table(["ряд", "срез", "величина", "значений ≤ 1,100", "минимум", "максимум"], rs), "",
            "### 12.6. Бутстрап (блок 44, B = 9999, seed 2811, тот же поток выборок, что П4): доля выборок ≥ 1,100 и точка, при которой доля ≤ 10 %", "",
            "D1* выборки — среднее по годам, где в выборке есть строки (как `evalq.d1`), пул строк года — с кратностью выбранных дат. «Требуемая точка» — значение точки (в единицах величины столбца «величина»), "
            "при сдвиге всех потерь пропорционально которого доля выборок ≥ 1,100 стала бы не больше 10 % (граница открыта: строго ниже).", "",
            *md_table(["ряд", "величина", "доля ≥ 1,100", "5-й процентиль", "медиана", "95-й процентиль", "требуемая точка", "относительно цели"], rbt), ""]


def p10_section(T: dict) -> list:
    sv, sr, bt, dm = T["P10_SVODKA"], T["P10_SREZY"], T["P10_BUTSTRAP"], T["P10_DM"].iloc[0]
    n = lambda k: f"{int(_item(sv, 'n_negative_' + k))} из {int(_item(sv, 'n_' + k))}"  # noqa: E731
    w = sr[sr["kind"] == "without_ticker"].pivot(index="key", columns="measure", values="delta_pct")
    y = sr[sr["kind"] == "without_year"].pivot(index="key", columns="measure", values="delta_pct")
    own = sr[sr["kind"] == "year"].set_index("key")
    tk = sr[sr["kind"] == "ticker"].set_index("key")
    rw = [[k, d2(w.loc[k, "m17_without"]), d2(w.loc[k, "d1_without"])] for k in w.index]
    ry = [[k, d2(y.loc[k, "m17_without"]), d2(y.loc[k, "d1_without"]), f(own.loc[k, "a"]), f(own.loc[k, "b"]), d2(own.loc[k, "delta_pct"])] for k in y.index]
    rt = [[k, f(r["a"]), f(r["b"]), d2(r["delta_pct"])] for k, r in tk.iterrows()]
    rb = [[r["stat"], pc(r["share_not_better"]), r["n_invalid"], d2(r["p05"]), d2(r["p50"]), d2(r["p95"])] for _, r in bt.iterrows()]
    return [f"## 13. П10. `{L6}` против исходной спецификации, общие строки ({NOTE})", "",
            f"Парная разность потерь на общих строках (дата × бумага): {int(_item(sv, 'n_rows_window'))} строк (до фильтра rv > 0 — {int(_item(sv, 'n_rows_common'))}); цель совпала побитно у доли {f(_item(sv, 'y_share_equal'))} строк, "
            f"максимум расхождения {sci(_item(sv, 'y_max_abs'))}. Δ = 100·(L6 / исходная − 1); отрицательная — потеря L6 ниже. Порога и решения по этому разделу нет.", "",
            f"- Δ М17 = {d2(_item(sv, 'delta_m17_pct'))}; Δ D1 = {d2(_item(sv, 'delta_d1_pct'))}; снижение печатного D1 до цели 1,100 — {d2(_item(sv, 'goal_over_d1_orig_pct'))}.",
            f"- Знак Δ без каждой бумаги: отрицательна {n('tick_m17')} по М17 и {n('tick_d1')} по D1; без каждого года: {n('year_m17')} по М17 и {n('year_d1')} по D1.",
            f"- На своих строках: потеря бумаги ниже у L6 в {n('tick_own')} бумаг; годовая потеря пулом ниже у L6 в {n('year_own')} лет.", "",
            "### 13.1. Δ без каждой бумаги", "", *md_table(["бумага без счёта", "Δ М17", "Δ D1"], rw), "",
            "### 13.2. Δ без каждого года и по годам", "", "Графы «без года» — Δ на остальных 8 годах (год убран); графы «потеря года» — пул строк этого года на своих строках.", "",
            *md_table(["год", "Δ М17 без года", "Δ D1 без года", "потеря года L6 (пул)", "потеря года исходной (пул)", "Δ года"], ry), "",
            "### 13.3. По бумагам (средняя потеря бумаги за 2017–2025)", "", *md_table(["бумага", "L6", "исходная", "Δ"], rt), "",
            "### 13.4. Бутстрап (блок 44, B = 9999, seed 2811, тот же поток, что П4): доля выборок, где потеря L6 не ниже потери исходной (ничья — «не ниже»)", "",
            *md_table(["величина", "доля «не ниже»", "нечисловых", "Δ* 5-й процентиль", "Δ* медиана", "Δ* 95-й процентиль"], rb), "",
            f"### 13.5. DM проекта (`stat/core.dm_m17`: Ньюи — Уэст, Бартлетт, лаг {int(dm['lag'])}, HLN; T = {int(dm['T'])} дат; без поправки на множественность)", "",
            *md_table(["статистика (HLN)", "p односторонний (L6 ниже)", "p обратной гипотезы", "p двусторонний"], [[f(dm["dm_hln"], 3), f(dm["p_one"]), f(dm["p_rev"]), f(dm["p_two"])]]), ""]


def goal_section(T: dict) -> list:
    c = T["P8_CELI"]
    g = lambda k: _item(c, k)  # noqa: E731
    note = c.loc[c["item"] == "target_definition", "note"].iloc[0]
    return [f"## 14. Определение цели h22 и таблица П8 ({NOTE})", "",
            f"Цель h22 — RV одного дня t+22 (`{g('target_definition')}`; {note}), а не среднее RV за 22 дня. Сверка с панелью: из {int(g('target_check_compared'))} строк ряда L6 с известной целью "
            f"совпали побитно с RV дня t+22 {int(g('target_check_equal_y'))}, со средним за 22 следующих дня — {int(g('target_check_equal_yc'))}. Поэтому шок одного дня попадает ровно в одну дату прогноза каждой бумаги.", "",
            f"- Даты прогноза с датой цели в 24.02–05.03.2022: {int(g('target_in_window_dates'))} ({', '.join(ru_date(x) for x in c.loc[c['item'] == 'target_in_window_dates', 'note'].iloc[0].split(': ')[-1].split(';'))}), строк {int(g('target_in_window_rows'))}, "
            f"доля М17 — {pc(float(g('target_in_window_share')))}.",
            f"- Даты, у которых интервал (d, t⁺] содержит 24.02.2022: {int(g('covers_dates'))}, строк {int(g('covers_rows'))}, доля М17 — {pc(float(g('covers_share')))}; из них дата {ru_date(g('covers_top_date'))} — "
            f"{pc(float(g('covers_top_share')))}, остальные {int(g('covers_rest_dates'))} — {pc(float(g('covers_rest_share')))}.", ""]
