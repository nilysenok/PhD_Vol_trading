"""Текст T19.md по таблицам `report`."""
from __future__ import annotations

import pandas as pd


def _fmt(x) -> str:
    return "—" if pd.isna(x) else (f"{x:.4f}" if isinstance(x, float) else str(x))


def table(df: pd.DataFrame, cols: list, heads: list) -> str:
    out = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(_fmt(r[c]) for c in cols) + " |" for _, r in df.iterrows()]
    return "\n".join(out)


def md(rows: pd.DataFrame, chk: pd.DataFrame, by: pd.DataFrame, tail: pd.DataFrame) -> str:
    head = ["version", "variant", "h", "n_rows", "m17_t19", "m17_common_same_rows", "m17_common_full_year_itog", "delta_common_vs_itog", "m17_seed_loss_mean", "goal", "vs_goal_pct", "bar_plus5", "bar_plus2", "level"]
    names = ["версия", "вариант", "h", "строк", "тест 2019, отдельный прогон", "строки 2019 общего ряда (размороженный)", "ITOG_2019.csv", "Δ общий ряд − ITOG", "справочно: среднее потерь зёрен", "цель",
             "к цели, % (минус — лучше)", "планка +5 %", "планка +2 %", "достигнута планка"]
    th = ["version", "kind", "n_rows", "n_tail", "tp_min", "tp_max", "mean_loss_tail", "mean_loss_head", "m17", "m17_head_only", "contrib_head", "contrib_tail"]
    tn = ["версия", "ряд", "строк", "из них t⁺ после 30.12.2019", "t⁺ с", "t⁺ по", "средняя потеря хвоста", "средняя потеря остальных", "М17 (4 284)", "М17 без хвоста", "вклад остальных", "вклад хвоста"]
    return "\n".join([
        "# T19 — тест 2019 по определению диссертации, отдельный прогон, полный год 4 284 строки (лист В10-T19b; заменяет В9-T19)", "",
        "Статус: разработка, после аудита; обучение t⁺ ≤ 2017-12-31, валидация 2018, заморозка на 2018-12-31, тест — все пары с датой d в 2019 году. Признаки, якоря, события, бары — по данным ≤ 2019-12-30;"
        " RV панели в (2019-12-30; 2020-02-10] — только цель строк года. Протокол — `RAZVEDKA.md`, `RAZVEDKA_V10.md`. QLIKE шкалы О, М17 (среднее по 17 бумагам); зёрна 42–44, потеря усредняется по зёрнам.",
        "Столбец «строки 2019 общего ряда» — тот же код, размороженный (PIT внутри 2019), на тех же ключах; сверка с `docs/plany/lgbm/itog/ITOG_2019.csv` — известный ответ (допуск 1e-9). Для H1-5.OBA общего ряда full нет.", "",
        table(rows, head, names), "", "## Известный ответ, воспроизводимость, границы чтения", "",
        table(chk.assign(ok=chk["ok"].map({True: "да", False: "НЕТ"})), ["check", "max_dln", "n", "ok"], ["проверка", "max |Δ ln F| / Δ", "строк", "ок"]), "",
        "## Хвост: строки, чья цель — январь–февраль 2020 года (разбор странности)", "", table(tail, th, tn), "",
        "## По бумагам", "", "Файл `T19_BY_TICKER.csv` (версия, вариант, бумага, QLIKE, строк).", ""])
