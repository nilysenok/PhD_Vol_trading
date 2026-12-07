"""Тексты таблиц приложения: по годам, по бумагам, сводная. Узкие `.md` (≤ 60 знаков в строке таблицы) и полные `.csv`; десятичная запятая в `.md`."""
from __future__ import annotations

import pandas as pd

from . import spec

HEAD = ("Статус: после независимой проверки; тест 2019 закрыт (не открывается). Разработка; строки позже 03.02.2026 не читались, отложенная выборка не открывалась.\n"
        "М17 — QLIKE (r = RV/F, потеря r − ln r − 1), среднее по строкам бумаги, затем по 17 бумагам; у h5 потеря строки — среднее по зёрнам. «–» — нет строк.\n"
        "Чтение А: строка — по году даты прогноза. Чтение Б: плюс дата цели не позже конца окна (31.12.2025; для окон с 2026 годом — 03.02.2026, там Б = А).\n")


ROLE = {"базовая": "баз.", "сравнение": "ср."}


def fmt(x, nd: int = 6) -> str:
    return "–" if x is None or x != x else f"{x:.{nd}f}".replace(".", ",")


def md(headers: list, rows: list) -> str:
    """Таблица markdown; строка шире `spec.WIDTH` знаков — отказ (до записи)."""
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    for ln in lines:
        if len(ln) > spec.WIDTH:
            raise ValueError(f"строка таблицы шире {spec.WIDTH}: {len(ln)} знаков: {ln}")
    return "\n".join(lines) + "\n"


def _year(y: str) -> str:
    return "янв–фев 26" if y == "2026" else y


def godam_md(g: pd.DataFrame) -> str:
    out = ["# М17 по годам (QLIKE; меньше — лучше)\n", HEAD,
           "Год — год даты прогноза. «новая» — итоговая версия LightGBM; «прежняя» — действующая до блока 07.12 (за 2026 год рядов нет). Строка «янв–фев 26» — 05.01–03.02.2026.\n"]
    for (code, label, role), d in g.groupby(["version", "label", "role"], sort=False):
        for r in ("A", "B"):
            x = d[d["reading"] == r]
            out += [f"## {label} · {role} · чтение {'А' if r == 'A' else 'Б'}\n", md(["год", "новая", "HAR-J", "прежняя"], [[_year(i.year), fmt(i.new), fmt(i.harj), fmt(i.old)] for i in x.itertuples()])]
    return "\n".join(out)


def bumagam_md(b: pd.DataFrame) -> str:
    out = ["# QLIKE по 17 бумагам (меньше — лучше)\n", HEAD,
           "Последняя строка таблицы — М17 (среднее по 17 бумагам). Тест 2019: строки 2019 года, прежних рядов нет; чтения равны, таблица одна.\n"]
    for (code, label, role, per, r), d in b.groupby(["version", "label", "role", "period", "reading"], sort=False):
        head = ["бумага", "новая", "HAR-J"] + (["прежняя"] if per != "тест 2019" else [])
        rows = [[i.ticker, fmt(i.new), fmt(i.harj)] + ([fmt(i.old)] if per != "тест 2019" else []) for i in d.itertuples()]
        rows.append(["М17", fmt(d["new"].mean()), fmt(d["harj"].mean())] + ([fmt(d["old"].mean())] if per != "тест 2019" else []))
        title = per if per == "тест 2019" else f"{spec.PER_SHORT[per]} · чтение {'А' if r == 'A' else 'Б'}"
        out += [f"## {label} · {role} · {title}\n", md(head, rows)]
    return "\n".join(out)


def dva_md(d: pd.DataFrame) -> str:
    out = ["# Два периода и два чтения: шесть чисел и строки сравнения\n", HEAD,
           "Тест 2019 — окно 2019 года (в столбцы периодов не входит). Базовые: h1 full, h5 full, h22 full с сигналом, три числа теста 2019.\n"]
    for p in spec.PERIODS:
        x = d[(d["window"] == p) & (d["reading"] == "A")].set_index("version")
        y = d[(d["window"] == p) & (d["reading"] == "B")].set_index("version")
        rows = [[f"{spec.FULL[c][0]} ({ROLE[spec.FULL[c][1]]})", fmt(x.m17[c]), fmt(y.m17[c])] for c in spec.FULL]
        out += [f"## {spec.PER_SHORT[p]}\n", md(["версия", "А", "Б"], rows)]
    t = d[d["window"] == "тест 2019"]
    ta, tb = t[t["reading"] == "A"].set_index("version"), t[t["reading"] == "B"].set_index("version")
    out += ["## Тест 2019\n", md(["версия", "А", "Б"], [[f"{spec.T19[c][0]} ({ROLE[spec.T19[c][1]]})", fmt(ta.m17[c]), fmt(tb.m17[c])] for c in spec.T19])]
    return "\n".join(out)
