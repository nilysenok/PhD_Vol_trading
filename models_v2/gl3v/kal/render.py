"""Текст `KAL.md` из таблиц (числа только из `tables.build`)."""
from __future__ import annotations

import pandas as pd

from . import spec


def _f(x, nd: int = 4) -> str:
    return "—" if x is None or (isinstance(x, float) and x != x) else f"{x:.{nd}f}"


def main_table(T: dict) -> list:
    """Главная таблица: М17 full КЛ0 против выбранной на dev поправки, по моделям × h."""
    full, sel = T["KAL_FULL.csv"], T["KAL_SEL.csv"]
    out = ["| модель | h | выбрана на dev | М17 full КЛ0 | М17 full выбранной | снижение full, % | снижение dev, % | принято по правилу | комментарий |", "|---|---|---|---|---|---|---|---|---|"]
    dev = T["KAL_DEV.csv"]
    for _, s in sel.iterrows():
        f = full[(full["model"] == s["model"]) & (full["h"] == s["h"])]
        if s["selected"] == "KL0" or f.empty:
            b = f["M17_KL0"].iloc[0] if len(f) else float("nan")
            out.append(f"| {s['label']} | {s['h']} | КЛ0 | {_f(b)} | {_f(b)} | 0,00 | — | нет | {s['note']} |")
            continue
        r = f[f["variant"] == s["selected"]].iloc[0]
        d = dev[(dev["model"] == s["model"]) & (dev["h"] == s["h"]) & (dev["variant"] == s["selected"])].iloc[0]
        out.append(f"| {s['label']} | {s['h']} | {s['selected'].replace('KL', 'КЛ')} | {_f(r['M17_KL0'])} | {_f(r['M17'])} | {_f(r['rel_pct'], 2)} | {_f(d['rel_pct'], 2)} | да | {s['note']} |")
    return out + [""]


def dev_table(T: dict) -> list:
    out = ["| модель | h | вариант | М17 dev КЛ0 | М17 dev | снижение, % | лет лучше из 5 | DM p (одност.) | принят |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in T["KAL_DEV.csv"].iterrows():
        out.append(f"| {r['model']} | {r['h']} | {r['variant'].replace('KL', 'КЛ')}{' ✔' if r['selected'] else ''} | {_f(r['M17_KL0'])} | {_f(r['M17'])} | "
                   f"{_f(r['rel_pct'], 2)} | {r['years_better']} | {_f(r['dm_p1'], 3)} | {'да' if r['accepted'] else 'нет'} |")
    return out + [""]


def render(T: dict, meta: dict) -> str:
    sel = T["KAL_SEL.csv"]
    n_sel = int((sel["selected"] != "KL0").sum())
    head = ["# Калибровка уровня прогнозов (А1, Ж-313 п. 1): КЛ0–КЛ6 на сохранённых рядах", "",
            f"Статус: **исследовательский результат**; выбор — на строгом dev (t⁺ ≤ 31.12.2021) по правилу `PROTOKOL_KAL.md` разд. 4, full 2017–2025 открыт ранее и здесь только считается. "
            f"Протокол sha {meta['protocol'][:12]}; код `kal` sha {meta['code'][:12]}; шкала О, М17 = среднее по 17 бумагам. Прежний вывод «критерий не пройден» не меняется; калиброванные ряды — отдельный столбец.", "",
            f"Ячеек «модель × h»: {len(sel)}; с поправкой по правилу: {n_sel}; без (КЛ0): {len(sel) - n_sel}. Полураспад КЛ6 — {meta['half_life']} сессий, порог 60 закрытых пар.", "",
            "## 1. Главная таблица: М17 full, КЛ0 против выбранной на dev поправки", ""]
    body = main_table(T) + ["## 2. Правило выбора на строгом dev: все варианты", ""] + dev_table(T)
    tail = ["## 3. Файлы", "", "`KAL_DEV.csv`, `KAL_FULL.csv`, `KAL_FULL_TICK.csv` (по бумагам), `KAL_FULL_YEAR.csv` (по годам), `KAL_C.csv` (оценённые c по годам и бумагам), `KAL_SEL.csv`; "
            "ряды — `data/regen/gl3v/KAL/KAL.<модель>.<вариант>.<окно>.h<h>.parquet`.", ""]
    return "\n".join(head + body + tail)


def code_meta() -> dict:
    from . import pit
    return {"protocol": spec.protocol_sha(), "code": spec.files_sha(), "half_life": pit.HALF_LIFE}


def csv_text(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, lineterminator="\n")
