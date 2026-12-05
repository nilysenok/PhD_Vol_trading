"""Окно 2019: XGBoost против теста 2019 HAR-J `K11.Jl15` отдельным прогоном — справочно, без теста значимости.

Ряда по дням отдельного прогона в ветке gl3-v-harj нет (ни `ITOG2/`, ни `POD/K11/`); есть сводный csv `ITOG2/T2019.csv` (QLIKE по 17 бумагам). Поэтому DM для этого
окна не считается: сравниваются уровни М17 и число бумаг, где QLIKE XGBoost (прогнозы года даты 2019, цель ≤ 31.12.2025) ниже. Основное сравнение окна 2019 — по строкам общего ряда full.
"""
from __future__ import annotations

from . import sravn_core as C, sravn_md as T

NOTE, NOTE_CSV = T.NOTE_2019, T.NOTE_2019_CSV


def level_rows(res_x: dict, t19: dict) -> list:
    """По h: М17 2019 XGBoost, М17 HAR-J отдельным прогоном (среднее 17 бумаг csv), разность, отношение %, число бумаг «XGBoost лучше»."""
    out = []
    for h in sorted(res_x):
        t = res_x[h]["by_ticker"]["2019_x"]
        if set(t.index) != set(t19[h]):
            raise C.Refusal(f"T2019 h{h}: наборы бумаг XGBoost и HAR-J (отдельный прогон) различаются")
        mx, mh = float(t.mean()), sum(t19[h].values()) / len(t19[h])
        if abs(mx - res_x[h]["windows"]["2019"]["m17_x"]) > 1e-9:
            raise C.Refusal(f"T2019 h{h}: М17 по бумагам не равен М17 окна 2019")
        out.append({"h": h, "mx": mx, "mh": mh, "razn": mx - mh, "pct": 100.0 * mx / mh, "better": sum(1 for k in t19[h] if float(t[k]) < t19[h][k])})
    return out


def levels_csv(rows: list) -> str:
    return T.csv_text(["h", "M17_XGBoost_2019", "M17_HARJ_otdelnyj_progon_2019", "raznost", "otnoshenie_pct", "bumag_XGBoost_luchshe", "primechanie"],
                      [[r["h"], T.f(r["mx"]), T.f(r["mh"]), T.f(r["razn"]), T.f(r["pct"], 2), f"{r['better']} из 17", NOTE_CSV + ", тест значимости не считался"] for r in rows])


def tickers_csv(res_x: dict, t19: dict) -> str:
    rows = []
    for h in sorted(res_x):
        t = res_x[h]["by_ticker"]["2019_x"]
        rows += [[h, k, T.f(float(t[k])), T.f(t19[h][k]), T.f(float(t[k]) - t19[h][k]), "да" if float(t[k]) < t19[h][k] else "нет"] for k in sorted(t19[h])]
    return T.csv_text(["h", "tiker", "qlike_XGBoost_2019", "qlike_HARJ_otdelnyj_progon_2019", "raznost", "XGBoost_luchshe"], rows)


def md_section(rows: list, res_x: dict, t19: dict) -> str:
    lv = T.md_table(["h", "М17 2019 XGBoost", "М17 2019 HAR-J, отдельный прогон", "разность", "отношение, %", "бумаг, где XGBoost лучше"],
                    [[r["h"], T.f(r["mx"]), T.f(r["mh"]), T.f(r["razn"]), T.f(r["pct"], 1), f"{r['better']} из 17"] for r in rows])
    tk = T.md_table(["бумага"] + [f"h{h} XGBoost / HAR-J отд." for h in sorted(res_x)],
                    [[k] + [f"{T.f(float(res_x[h]['by_ticker']['2019_x'][k]), 4)} / {T.f(t19[h][k], 4)}" for h in sorted(res_x)] for k in sorted(t19[1])])
    return ("### Окно 2019: XGBoost против HAR-J `K11.Jl15` отдельным прогоном (справочно)\n\n"
            f"{NOTE}. В таблице окна 2019 выше HAR-J — строки общего ряда full (оценка другая). Отдельный прогон теста 2019 (обучение 2014–2017, валидация 2018) есть "
            "только как сводные числа по 17 бумагам (`ITOG2/T2019.csv`, ITOG.md, разд. 4; sha256 сверен); по ним — уровни и число бумаг, **без теста значимости** "
            "(ряда по дням нет). XGBoost — прогнозы года даты 2019.\n\n" + lv + "\n\nПо бумагам (QLIKE 2019; полная таблица — `T2019_OTDELNYJ_PO_BUMAGAM.csv`):\n\n" + tk)
