"""Лист H22: USTOJCHIVOST_H22.md собирается только из csv каталога листа (никаких чисел, вписанных руками)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .h22_tables import WIN_NAME

CSV = ("P1_TOCHKA", "P2_BEZ_BUMAGI", "P2_SVODKA", "P3_PO_GODAM", "P3_BEZ_GODA", "P4_BUTSTRAP", "P5_ZERNA", "P6_PO_BUMAGAM", "SVERKA", "VERDIKT", "VHODY",
       "P7_VYHODNYE", "P8_SVODKA", "P8_TOP10", "P8_MESYACY", "P8_BEZ_DAT", "P8_BUTSTRAP_DATA", "P4_SVERKA_BOOT",
       "P8_CELI", "P9_TOCHKA", "P9_ZERNA", "P9_SREZY", "P9_SVODKA", "P9_BUTSTRAP", "P10_SVODKA", "P10_SREZY", "P10_BUTSTRAP", "P10_DM")


def load(d: Path) -> dict:
    return {n: pd.read_csv(d / f"{n}.csv") for n in CSV}


def f(x, n: int = 4) -> str:
    return "—" if pd.isna(x) else f"{x:.{n}f}".replace(".", ",")


def pc(x) -> str:
    return "—" if pd.isna(x) else f"{100 * x:.1f} %".replace(".", ",")


def yn(x) -> str:
    return "да" if bool(x) else "нет"


def sci(x) -> str:
    """Малое расхождение: ровно ноль — «0», иначе экспоненциальная запись с запятой (`1,2e-16`)."""
    return "0" if float(x) == 0 else f"{float(x):.1e}".replace(".", ",")


def md_table(head: list, rows: list) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def nowk_line(T: dict) -> str:
    """Строка «Справочно» для окна без выходных сессий: П1, П2 (сколько из 17 значений «без бумаги» ≤ 1,100), доля бутстрапа и определение выходной сессии — только из csv."""
    s, p1, b, w = T["P2_SVODKA"], T["P1_TOCHKA"], T["P4_BUTSTRAP"], dict(zip(T["P7_VYHODNYE"]["item"], T["P7_VYHODNYE"]["value"]))
    s = s[(s["version"] == "UPR8.XG22.L6") & (s["window"] == "nowk")].iloc[0]
    p1 = p1[(p1["version"] == "UPR8.XG22.L6") & (p1["window"] == "nowk")].iloc[0]
    b = b[(b["window"] == "nowk") & b["scheme"].str.contains("блок 44")].iloc[0]
    p2 = "выполнено" if s["n_ok"] == s["n"] else f"не выполнено: {s['n_ok']} из {s['n']} значений «без бумаги» ≤ 1,100 (без {s['max_ticker']} — {f(s['max'])})"
    return (f"Справочно, окно без выходных сессий (формулировку вердикта не выводим: зёрна П5 на этом окне не считались): П1 {'выполнено' if p1['ok'] else 'не выполнено'} (М17 {f(p1['m17'])}), "
            f"П2 {p2}, доля бутстрапа ≥ 1,100 — {pc(b['share_ge'])}. Выходная сессия — строка с датой прогноза в субботу или воскресенье (`dayofweek ≥ 5`, "
            f"`common/m17_extra.extra_cols`, `P7_VYHODNYE.csv`; VERIFY_H22.md п. 4): исключено строк: {w['rows_weekend']} из {w['rows_osn']} (дат: {w['dates_weekend']}), "
            f"из них строк до 2025 года: {w['rows_weekend_before_2025']} (дат: {w['dates_weekend_before_2025']}, воскресений среди них {w['rows_sunday_before_2025']}) — по замечанию проверяющего это рабочие субботы по переносу, а не торги выходного дня.")


def verdict_section(T: dict) -> list:
    v = T["VERDIKT"]
    main = v[(v["window"] == "osn") & (v["id"] != "ВЕРДИКТ")]
    text = v[(v["window"] == "osn") & (v["id"] == "ВЕРДИКТ")].iloc[0]["rule"]
    ref = v[(v["window"] == "strict") & (v["id"] == "ВЕРДИКТ")].iloc[0]["rule"]
    rows = [[r["id"], r["rule"], f(r["value"]) if r["id"] != "П4" else pc(r["value"]), f(r["threshold"], 3) if r["id"] != "П4" else pc(r["threshold"]), yn(r["ok"])] for _, r in main.iterrows()]
    return ["## 1. Вердикт (выведен скриптом по правилам PRAVILA.md §2)", "", f"**{text}.**", "",
            *md_table(["условие", "правило", "значение", "порог", "выполнено"], rows), "",
            f"Справочно, строгое окно (та же функция вердикта): {ref}.", "", nowk_line(T), ""]


def point_section(T: dict) -> list:
    p = T["P1_TOCHKA"]
    rows = [[r["version"], WIN_NAME[r["window"]], r["n_rows"], f(r["m17"]), f(r["d1"]), yn(r["ok"])] for _, r in p.iterrows()]
    return ["## 2. П1. Точка", "", "М17 — среднее по 17 бумагам от средней потери бумаги; D1 — среднее годовых пул-значений (справочно, цель 1,100 назначена на М17). Основная строка — `UPR8.XG22.L6`; `T2S4.Kc` — справочно.", "",
            *md_table(["версия", "окно", "строк", "М17", "D1", "М17 ≤ 1,100"], rows), ""]


def loto_section(T: dict) -> list:
    s, t = T["P2_SVODKA"], T["P2_BEZ_BUMAGI"]
    srows = [[r["version"], WIN_NAME[r["window"]], f(r["min"]), r["min_ticker"], f(r["max"]), r["max_ticker"], f"{r['n_ok']} из {r['n']}", sci(r["diff17"])] for _, r in s.iterrows()]
    t = t[t["window"] == "osn"].sort_values("m_without", ascending=False)
    trows = [[r["ticker"], f(r["q"]), f(r["m_without"]), yn(r["ok"])] for _, r in t.iterrows()]
    return ["## 3. П2. Без каждой бумаги по очереди (среднее остальных 16)", "",
            *md_table(["версия", "окно", "минимум", "бумага", "максимум", "бумага", "≤ 1,100", "расхождение формулы на 17 бумагах с m17"], srows), "",
            "`UPR8.XG22.L6`, основное окно (по убыванию значения «без бумаги»):", "", *md_table(["бумага без счёта", "средняя потеря бумаги", "М17 без неё", "≤ 1,100"], trows), ""]


def years_section(T: dict) -> list:
    g, w = T["P3_PO_GODAM"], T["P3_BEZ_GODA"]
    o, s = g[g["window"] == "osn"], g[g["window"] == "strict"].set_index("year")
    rows = [[r["year"], r["n_rows"], f(r["pooled"]), f(r["m17_year"]), pc(r["share_rows"]), pc(r["share_pooled"]), pc(r["share_m17"]),
             f(s.loc[r["year"], "pooled"]), f(s.loc[r["year"], "m17_year"])] for _, r in o.iterrows()]
    wo, ws = w[w["window"] == "osn"], w[w["window"] == "strict"].set_index("year_removed")
    wrows = [[("без " + str(r["year_removed"])) + (" (по заданию отдельно)" if r["year_removed"] == 2022 else ""), f(r["m17_without"]), f(r["d1_without"]), f(ws.loc[r["year_removed"], "m17_without"])] for _, r in wo.iterrows()]
    return ["## 4. П3. По годам (порога нет — описательно)", "",
            "Годовое значение пулом (слагаемое D1) и М17 года; доли — в сумме потерь строк, в сумме годовых пулов, в сумме годовых М17. В строке «итого»: D1 и М17 за 9 лет. Две последние графы — строгое окно.", "",
            *md_table(["год", "строк", "пул", "М17 года", "доля в сумме потерь строк", "доля в сумме пулов", "доля в сумме М17 лет", "пул (строгое)", "М17 года (строгое)"], rows), "",
            "Без каждого года по очереди (8 лет в строке; D1 и М17 пересчитаны на оставшихся годах):", "",
            *md_table(["год убран", "М17", "D1", "М17 (строгое окно)"], wrows), ""]


def boot_section(T: dict) -> list:
    b = T["P4_BUTSTRAP"]
    rows = [[WIN_NAME[r["window"]].split(" (")[0], r["scheme"], r["block"] or "—", r["B"], pc(r["share_ge"]), f(r["p05"]), f(r["p50"]), f(r["p95"]), r["n_invalid"]] for _, r in b.iterrows()]
    return ["## 5. П4. Бутстрап М17 (seed 2811, B = 9999): доля выборок с М17* ≥ 1,100", "",
            "Основная схема — стационарный по датам (Политис — Романо, `stat/boot`), средний блок 44; условие листа — доля ≤ 10 %. Остальные схемы справочно, без порога.", "",
            *md_table(["окно", "схема", "блок", "B", "доля ≥ 1,100", "5-й процентиль", "медиана", "95-й процентиль", "нечисловых"], rows), ""]


def tail_section(T: dict) -> list:
    z, p6 = T["P5_ZERNA"], T["P6_PO_BUMAGAM"]
    zrows = [[r["seed"], f(r["m17_osn"]), yn(r["ok_osn"]), f(r["m17_strict"]), yn(r["ok_strict"])] for _, r in z.iterrows()]
    brows = [[r["rank_desc"], r["ticker"], r["n_rows"], f(r["q"]), f(r["contrib"]), pc(r["share"])] for _, r in p6.iterrows()]
    return ["## 6. П5. Зёрна по отдельности (потери зерна, КЛ0)", "", *md_table(["зерно", "М17 основное", "≤ 1,100", "М17 строгое", "≤ 1,100"], zrows), "",
            "## 7. П6. По бумагам (основное окно; ранг 1 — наибольшая потеря)", "", *md_table(["ранг", "бумага", "строк", "средняя потеря", "вклад в М17", "доля вклада"], brows), ""]
