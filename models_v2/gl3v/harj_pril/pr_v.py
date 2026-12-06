"""HARJ-PRIL, `P_v_goda.md`: QLIKE по годам 2017–2025 и январь–февраль 2026, три горизонта, оба усреднения (по бумагам — М17 года; пул строк года). Источники — `ITOG2/PERIOD_GODA.csv`, `ITOG2/GODA.csv` (цели таблицы 3.2)."""
from __future__ import annotations

from . import pr_fmt as F, pr_src as R

FILE = "P_v_goda.md"
HEAD = ["период", "М17", "пул", "цель", "дат"]
LAB = {"до 2025 (М17)": "до 2025", "среднее по годам (9)": "ср. по годам", "до 03.02.2026 (М17)": "до 03.02.26", "янв–фев 2026": "янв–фев 26"}
GOAL_KEY = {"до 2025 (М17)": "итог", "среднее по годам (9)": "среднее девяти годовых"}


def rows_h(g, goals, h: int) -> list:
    s, t = g[g["h"] == h], goals[goals["h"] == h].set_index("год")
    out = []
    for _, r in s.iterrows():
        key = str(r["строка"])
        goal = t.loc[GOAL_KEY.get(key, key), "цель_табл_3_2"] if GOAL_KEY.get(key, key) in t.index else None
        out.append([LAB.get(key, key), F.num(r["М17"]), F.num(r["пул_строк"]), "—" if goal is None else F.num(goal, 3), str(int(r["дат"]))])
    return out


def concl(g, h: int) -> str:
    y = g[(g["h"] == h) & g["строка"].astype(str).str.fullmatch(r"20\d\d")].set_index("строка")["М17"]
    jf = g[(g["h"] == h) & (g["строка"] == "янв–фев 2026")].iloc[0]
    return f"На h{h} наибольший QLIKE по бумагам в {y.idxmax()} году ({F.num(y.max())}), наименьший в {y.idxmin()} ({F.num(y.min())}); январь–февраль 2026 — {F.num(jf['М17'])} на {int(jf['дат'])} датах."


def build() -> str:
    d = F.Doc("в", "Приложение (в): QLIKE по годам", [R.STATUS, "Источники: `docs/plany/harj/ITOG2/PERIOD_GODA.csv`, `GODA.csv` (таблица 3.2). «М17» — М17 года (среднее по 17 бумагам); «пул» — пул строк года; «цель» — цель таблицы 3.2 диссертации; «дат» — число дат прогноза. Год — год даты прогноза; «янв–фев 26» — прогнозы 2026 года с датой цели не позже 03.02.2026 (в среднее по годам не входит); «ср. по годам» — среднее девяти годовых 2017–2025.", R.BUILD])
    g, goals = R.csv("ITOG2/PERIOD_GODA.csv"), R.csv("ITOG2/GODA.csv")
    for h in R.H:
        d.table(f"QLIKE по годам, горизонт h{h}, оба усреднения", HEAD, rows_h(g, goals, h), concl(g, h))
    return d.text()
