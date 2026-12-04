"""HARJ-ITOG2: текст раздела 6 про строки сравнения (`USTOJCH_SRAVNENIE.csv`): сводная таблица (версия × D, исключения, бутстрап; с фильтром и без) и подробные таблицы. Числа — только из таблицы `tab`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import i2_spec as S, i2_sravn as R, i2_tekst as T

md, H = T.md, S.HORIZONS
BANDS = R.BANDS
NA = "не применимо"


def short(r) -> str:
    i = str(r["id"])
    return "точные версии" if i.startswith("по горизонтам") else f"{i} (базовая)" if r["роль"] == "базовая" else i


def num(x: float, n: int = 4) -> str:
    return "—" if not np.isfinite(x) else f"{x:.{n}f}"


def counts(r, pre: str) -> str:
    return " / ".join(str(int(r[f"{pre}_D_не_выше_{b:g}%"])) for b in BANDS) + f" из {int(r[f'{pre}_всего'])}"


def pairs(tab: pd.DataFrame) -> list:
    """[(строка с фильтром или «как есть», строка без фильтра | None)] по версиям в порядке таблицы."""
    out = []
    for vid in dict.fromkeys(tab["id"]):
        d = tab[tab["id"] == vid]
        first = d.iloc[0]
        second = d[d["фильтр"] == S.FILTERS[1]]
        out.append((first, second.iloc[0] if len(second) else None))
    return out


def summary(tab: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a, b in pairs(tab):
        for r, flt in ((a, a["фильтр"]), (b, S.FILTERS[1])):
            if r is None:
                rows.append({"версия": short(a), "фильтр": flt, "D, %": NA, "основа D": NA, "без года: D ≤ 2 / 3 / 5 %": NA, "без бумаги: D ≤ 2 / 3 / 5 %": NA, "бутстрап: доля D ≤ 2 / 3 / 5 %": NA})
                continue
            rows.append({"версия": short(r), "фильтр": flt, "D, %": num(r["D_%"], 6), "основа D": "шесть чисел" if r["D_основа"] == "шесть чисел" else "три числа full",
                         "без года: D ≤ 2 / 3 / 5 %": counts(r, "год"), "без бумаги: D ≤ 2 / 3 / 5 %": counts(r, "бумага"),
                         "бутстрап: доля D ≤ 2 / 3 / 5 %": " / ".join(num(r[f"буст_доля_D_не_выше_{b:g}%"], 5) for b in BANDS)})
    return pd.DataFrame(rows)


def points(tab: pd.DataFrame) -> pd.DataFrame:
    cols = {"версия": None, "фильтр": None, **{f"F{h}": f"М17 full h{h}" for h in H}, **{f"откл_F{h}_%": f"откл. h{h}, %" for h in H}, **{f"T{h}": f"тест 2019 h{h}" for h in H}, **{f"откл_T{h}_%": f"откл. T h{h}, %" for h in H}}
    d = tab.assign(версия=[short(r) for _, r in tab.iterrows()])[list(cols)]
    d = d.rename(columns={k: v for k, v in cols.items() if v})
    return d.assign(**{"D, %": [num(x, 6) for x in tab["D_%"]], "D_справочно_со_строками_2019, %": [num(x, 6) for x in tab["D_справочно_со_строками_2019_общего_ряда_%"]]})


def spread(tab: pd.DataFrame, pre: str) -> pd.DataFrame:
    rows = [{"версия": short(r), "фильтр": r["фильтр"], **{f"М17 full h{h}: мин / макс": f"{num(r[f'{pre}_F{h}_мин'])} / {num(r[f'{pre}_F{h}_макс'])}" for h in H}, "D ≤ 2 / 3 / 5 %": counts(r, pre)} for _, r in tab.iterrows()]
    return pd.DataFrame(rows)


def boot(tab: pd.DataFrame) -> pd.DataFrame:
    rows = [{"версия": short(r), "фильтр": r["фильтр"], **{f"М17 full h{h}: p10–p90": f"{num(r[f'буст_F{h}_p10'])}–{num(r[f'буст_F{h}_p90'])}" for h in H},
             **{f"доля D ≤ {b:g} %": num(r[f"буст_доля_D_не_выше_{b:g}%"], 5) for b in BANDS}} for _, r in tab.iterrows()]
    return pd.DataFrame(rows)


def sec6_head(tab: pd.DataFrame) -> str:
    """Начало раздела 6: сводная таблица версий (базовая — первой), правила сравнения."""
    return ("Базовая HAR-J — `K11.Jl15` (решение владельца 04.12.2026). Строки сравнения (K5.k1-N-W6, K9.B60-W55, K10.Jlag-625, точные версии; справочно K5.k1-W6 и формула 2.6 K3.S1) посчитаны ТЕМ ЖЕ методом на своих рядах: "
            "те же исключения (9 лет, 17 бумаг), тот же бутстрап (seed 2811, B = 9999, блок 44, реплика общая для трёх горизонтов), та же мера D (`USTOJCH_SRAVNENIE.csv`).\n\n"
            f"**Сводная таблица** (D — наибольшее по модулю из шести отклонений; «без года» — девять случаев, «без бумаги» — семнадцать; «бутстрап» — доля реплик с D ≤ 2 / 3 / 5 %):\n\n{md(summary(tab), 4)}\n\n"
            "У точных версий отдельного прогона теста 2019 нет: **D — по трём числам full, с остальными строками несравнима** (справочно D со строками 2019 общего ряда — столбец в таблице точек ниже; как в разделе 7). "
            "«Без фильтра» там, где ряд не имеет фильтра корневой/степенной формы (точные версии — готовые ряды; формула 2.6 — логарифмы), — не применимо.\n")


def sec6_tail(tab: pd.DataFrame) -> str:
    """Подробные таблицы строк сравнения: точки, без года, без бумаги, бутстрап."""
    return (f"### Строки сравнения: точки и D\n\n{md(points(tab), 4)}\n\n"
            f"### Строки сравнения: без каждого года (9 случаев; тест 2019 у версий с отдельным прогоном не меняется)\n\n{md(spread(tab, 'год'))}\n\n"
            f"### Строки сравнения: без каждой бумаги (17 случаев; тест 2019 — по тем же 16 бумагам)\n\n{md(spread(tab, 'бумага'))}\n\n"
            f"### Строки сравнения: бутстрап (интервалы 10–90 %, доли реплик с D не выше 2 / 3 / 5 %)\n\n{md(boot(tab))}\n")
