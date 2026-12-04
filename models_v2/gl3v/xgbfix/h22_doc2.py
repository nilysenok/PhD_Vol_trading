"""Лист H22: окончание сборки USTOJCHIVOST_H22.md — П7, сверка происхождения, оговорки, шапка."""
from __future__ import annotations

from .h22_doc import boot_section, f, loto_section, md_table, pc, point_section, tail_section, verdict_section, years_section, yn
from .h22_doc3 import sverka_section
from .h22_doc4 import deviations_section, p8_section
from .h22_doc5 import goal_section, p9_section, p10_section, summary_lines
from .h22_tables import WIN_NAME


def p7_section(T: dict) -> list:
    p1, s, b, z = T["P1_TOCHKA"], T["P2_SVODKA"], T["P4_BUTSTRAP"], T["P5_ZERNA"]
    rows = []
    for w in ("osn", "strict", "nowk"):
        a = p1[(p1["version"] == "UPR8.XG22.L6") & (p1["window"] == w)].iloc[0]
        c = s[(s["version"] == "UPR8.XG22.L6") & (s["window"] == w)].iloc[0]
        q = b[(b["window"] == w) & (b["scheme"].str.contains("блок 44"))].iloc[0]
        rows.append([WIN_NAME[w], a["n_rows"], f(a["m17"]), yn(a["ok"]), f(c["max"]), c["max_ticker"], f"{c['n_ok']} из {c['n']}", pc(q["share_ge"])])
    zw = ", ".join(f"{r['seed']}: {f(r['m17_strict'])}" for _, r in z.iterrows())
    return ["## 8. П7. Справочно: строгое окно и окно без выходных сессий", "",
            "Признак выходной сессии в проекте есть (`m17_extra`: дата прогноза — суббота или воскресенье), окно посчитано. Строгое окно исключает строки, у которых дата цели позже 31.12.2025 (последние 22 строки каждой бумаги).", "",
            *md_table(["окно", "строк", "М17", "≤ 1,100", "наибольшее «без бумаги»", "бумага", "«без бумаги» ≤ 1,100", "доля бутстрапа ≥ 1,100 (блок 44)"], rows), "",
            f"Зёрна на строгом окне — М17: {zw}.", ""]


def build(T: dict) -> str:
    v = T["VERDIKT"]
    vd = v[(v["window"] == "osn") & (v["id"] == "ВЕРДИКТ")].iloc[0]["rule"]
    p1 = T["P1_TOCHKA"]
    n = {w: int(p1[(p1["version"] == "UPR8.XG22.L6") & (p1["window"] == w)].iloc[0]["n_rows"]) for w in ("osn", "strict")}
    seeds = ", ".join(str(x) for x in T["P5_ZERNA"]["seed"])
    head = ["# Устойчивость цели 1,100 у XGBoost h22 `UPR8.XG22.L6` (лист H22, X-003)", "",
            "Статус: просмотр на full 2017–2025, потолок (одна версия, цель назначена до счёта; пороги PRAVILA.md §2 не менялись). Модель не переобучалась и не менялась. "
            "Файл собран скриптом `models_v2/gl3v/xgbfix/h22_run.py` из csv этого каталога; `--check` пересобирает и сверяет, ничего не пишет. sha входов и кода — `VHODY.csv`.", "",
            f"**Итог: {vd}.**", "", *summary_lines(T),
            f"Метрика — М17 (`common/m17.py`), прогноз — среднее потерь зёрен ({seeds}), КЛ0; окно основное — как в R14 (даты прогноза 2017–2025; {n['osn']} строк, из них {n['osn'] - n['strict']} с датой цели в 2026), строгое — дата цели ≤ 31.12.2025 ({n['strict']} строк).", ""]
    parts = [verdict_section, point_section, loto_section, years_section, boot_section, tail_section, p7_section, sverka_section, p8_section, deviations_section, p9_section, p10_section, goal_section]
    return "\n".join(head + [line for fn in parts for line in fn(T)]) + "\n"
