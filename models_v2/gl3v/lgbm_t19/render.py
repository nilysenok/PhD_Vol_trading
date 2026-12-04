"""Текст T19.md по таблицам `report`."""
from __future__ import annotations

import pandas as pd


def _fmt(x) -> str:
    return "—" if pd.isna(x) else (f"{x:.4f}" if isinstance(x, float) else str(x))


def table(df: pd.DataFrame, cols: list, heads: list) -> str:
    out = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(_fmt(r[c]) for c in cols) + " |" for _, r in df.iterrows()]
    return "\n".join(out)


def md(rows: pd.DataFrame, chk: pd.DataFrame, by: pd.DataFrame) -> str:
    head = ["version", "variant", "h", "n_rows", "m17_t19", "m17_common_same_rows", "m17_common_full_year_itog", "goal", "vs_goal_pct", "bar_plus5", "bar_plus2", "level"]
    names = ["версия", "вариант", "h", "строк", "тест 2019 (отдельный прогон)", "общий ряд, те же строки (размороженный)", "общий ряд, полный год (ITOG_2019, справочно)", "цель",
             "к цели, % (минус — лучше)", "планка +5 %", "планка +2 %", "достигнута планка"]
    return "\n".join([
        "# T19 — тест 2019 по определению диссертации, отдельный прогон (лист В9-T19)", "",
        "Статус: разработка, после аудита; обучение t⁺ ≤ 2017-12-31, валидация 2018, тест 2019; данные ≤ 2019-12-30. Протокол — `RAZVEDKA.md`. QLIKE шкалы О, М17 (среднее по 17 бумагам); зёрна 42–44, потеря усредняется по зёрнам.",
        "**Строки теста — только пары с t⁺ ≤ 2019-12-30** (последние h сессий года цели не имеют: h1 — 1, h5 — 5, h22 — 22 на бумагу). Столбец «общий ряд, те же строки» — тот же код в размороженном протоколе (параметры PIT внутри 2019) на тех же ключах: сравнивать с ним. Цель 0,284 / 0,372 / 0,445 и «полный год» — 4 284 строки: прямо не сопоставимы с числом на урезанном наборе.", "",
        table(rows, head, names), "", "## Известный ответ и границы чтения", "",
        table(chk.assign(ok=chk["ok"].map({True: "да", False: "НЕТ"})), ["check", "max_dln", "n", "ok"], ["проверка", "max |Δ ln F|", "строк", "ок"]), "",
        "## По бумагам", "", "Файл `T19_BY_TICKER.csv` (версия, вариант, бумага, QLIKE, строк).", ""])
