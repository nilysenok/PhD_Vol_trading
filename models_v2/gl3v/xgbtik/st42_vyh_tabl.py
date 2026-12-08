"""Лист ЗК-Л1: тексты `VYHODNYE.md` и `VYHODNYE.csv` по результату `st42_vyhodnye.compute()` — чистые функции, ничего не читают и не пишут; таблицы md — в блоках не шире 60 знаков."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.xgbtik import st37_tabl as T
from models_v2.gl3v.xgbtik import st42_vyhodnye as V


def _head(res: dict) -> list:
    return T.head_lines(res, "")[1:]


def text_rule(res: dict) -> str:
    c = res["checks"][0]
    y, tot = res["years"], res["years"]["strok"].sum()
    return (
        "## Что именно задето\n\n"
        "Правило (карточка круга 11, п. 3; код `st35_derive.weekend_mask`): у строки, дата ПРОГНОЗА которой — суббота или воскресенье (`weekday ≥ 5`), поправка деревьев равна нулю: ŷ (логарифм прогноза) = ŷ опоры "
        "(логарифмическая HAR по панели 17 бумаг, без деревьев), при любой доле, и при доле 100 %. День недели берётся по дате прогноза, не по дате цели. «Задет» = прогноз версии на этой строке — прогноз опоры; "
        "в форме версии (`f` ряда) он отличается от `f` опоры лишь сдвигом s² (остатки валидации версии и опоры свои): |f / опора − 1| на задетых строках (`ryady_x026`) на h1 / h5 / h22 — медиана "
        + " / ".join(T.fc(100 * x["med_shift"], 3) for x in res["checks"]) + " %, максимум " + " / ".join(T.fc(100 * x["max_shift"], 3) for x in res["checks"])
        + " %. Тот же запрет действует и на строках обучения и валидации (`st35_derive.assemble`; выходные даты в них — только рабочие субботы календаря).\n\n"
        "## Горизонты\n\n"
        "Запрет действует на всех трёх горизонтах — 1, 5 и 22: в коде нет условия по h (`st35_derive.assemble`, `shrink_ban`), в мете ячеек версии у каждого горизонта правило записано (`weekend_rule`), "
        f"и числа совпали: на каждом h задето {c['repl']} строк из {c['n_rows']} на {c['dates']} датах (панель = `repl` рядов `ryady_x026` = сумма `n_test_weekend` ячеек версии). "
        f"Всего: {int(tot)} строк ({T.fc(100.0 * tot / y['strok_goda'].sum(), 2)} % строк 2017–2025) на {int(y['dat'].sum())} датах; из них до 2025 года — {int(y[y['god'] < 2025]['strok'].sum())} строк на "
        f"{int(y[y['god'] < 2025]['dat'].sum())} датах ({'все субботы' if int(y[y['god'] < 2025]['vs'].sum()) == 0 else 'есть воскресенья'}), в 2025 — {int(y[y['god'] == 2025]['strok'].iloc[0])} строк на {int(y[y['god'] == 2025]['dat'].iloc[0])} датах.\n\n")


def text_notes(res: dict) -> str:
    lone = ", ".join(str(x.date()) for x in res["lone"]) or "нет"
    y = res["years"]
    match = f"выходные даты календаря с 2017 года ({len(res['cal_wk'])}) совпали с датами панели до 2025 года" if res["cal_match"] else "выходные даты календаря с 2017 года НЕ совпали с датами панели до 2025 года"
    return (
        "## Как помечены даты\n\n"
        f"«Рабочая суббота (перенос)» — дата есть в календаре торгов MOEX (`data/calendar/torgovye_dni_moex.csv`, строки до {res['cal_end'].date()}): {match}; воскресений до 2025 года в панели {int(y[y['god'] < 2025]['vs'].sum())}. "
        "«Торги выходного дня» — даты вне календаря, то есть все даты 2025 года (календарь файла за 2025 год не содержит). "
        f"Оговорка: суббота без воскресной сессии на следующий день после конца календаря — {lone}; если по производственному календарю она была переносом рабочего дня, пометка этой даты — «рабочая суббота», "
        "это внешний факт, файлом проекта не подтверждён, пометка по правилу «вне календаря» не менялась.\n\n")


def render_md(res: dict) -> str:
    h = _head(res)
    out = ("# Запрет поправки деревьев по выходным: какие даты он задел (блок X-032, п. 2; лист ЗК-Л1)\n\n" + "\n\n".join(h[:3]) + "\n\nИсточники и sha256 входов:\n" + "\n".join(f"- {s}" for s in h[4:]) + "\n\n")
    out += text_rule(res) + "## Сводка по годам (на горизонт; на всех h одинаково)\n\n" + T.fence(V.years_rows(res)) + "\n«всего» — строк прогноза года на горизонт; «задето» — строк с датой-выходным; доля — задето к всего; «раб.сб» — из дат-суббот рабочих (перенос).\n\n"
    out += "## Сверка\n\n" + T.fence(V.check_rows(res)) + "\n" + text_notes(res)
    out += "## Даты 2017–2024 (рабочие субботы), число бумаг со строкой\n\n" + T.fence(V.dates_rows(res, range(2017, 2025))) + "\n"
    out += "## Даты 2025 года (торги выходного дня), число бумаг со строкой\n\n" + T.fence(V.dates_rows(res, [2025])) + "\n"
    return out


def render_csv(res: dict) -> str:
    rows = [{"tip": "data", "god": int(r["god"]), "data": str(r["data"].date()), "den": r["den"], "bumag": int(r["bumag"]), "dat": 1, "strok": int(r["bumag"]), "strok_goda": None, "dolya_pct": None, "pometka": r["pometka"]}
            for _, r in res["table"].iterrows()]
    rows += [{"tip": "god", "god": int(r["god"]), "data": None, "den": None, "bumag": None, "dat": int(r["dat"]), "strok": int(r["strok"]), "strok_goda": int(r["strok_goda"]), "dolya_pct": r["dolya_pct"], "pometka": None}
             for _, r in res["years"].iterrows()]
    df = pd.DataFrame(rows).astype({"bumag": "Int64", "strok_goda": "Int64"})  # пустое место в целом столбце делало его вещественным: «17.000000»
    return T.csv_text(df, T.head_lines(res, "VYHODNYE.csv: tip=data — дата прогноза в субботу или воскресенье (бумаг со строкой, пометка), tip=god — сводка года (дат, строк, строк года на горизонт, доля %); одинаково на h 1, 5, 22"))


def render(res: dict) -> dict:
    return {"VYHODNYE.md": render_md(res), "VYHODNYE.csv": render_csv(res)}
