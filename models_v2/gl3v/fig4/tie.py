"""Связь рисунков с таблицами: числа CSV рисунка равны ячейкам `TAB_ITOG_*` (3.1–3.6) или рядам тех же версий (3.7–3.9)."""
from __future__ import annotations

import csv

from . import spec
from .src import cell, num

EPS = 1 / 10 ** 6  # CSV и таблицы хранят шесть знаков


def read_csv(path) -> list:
    """Файл FIG_ITOG_<н>.csv -> строки с числами в числовых столбцах (x — число)."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("первоначальная", "воспроизведённая", "итоговая", "полная_М17_табл_3.6"):
            r[k] = num(r[k])
        r["x"] = int(r["x"])
    return rows


def _same(a, b) -> bool:
    return (a is None and b is None) or (a is not None and b is not None and abs(a - b) < EPS)


def _expected(fig, r: dict, tabs: dict, field: str):
    """Ячейка таблицы, из которой должна быть взята величина строки CSV."""
    if fig.kind in ("pair_h", "pair_all"):
        return cell(tabs["3.1"], f"H={r['x']}", r["ряд"], field)
    members = dict(spec.CATS).get(r["ряд"], (r["ряд"],))
    vals = [cell(tabs["3.5"], m, f"H = {r['x']}", field) for m in members]
    return None if any(v is None for v in vals) else sum(vals) / len(vals)


def _year_problems(fig, rows: list, tabs: dict) -> list:
    bad = []
    for r in rows:
        tag = f"{fig.num} {r['ряд']} {r['x']}"
        full = cell(tabs["3.6"], r["ряд"], f"H = {fig.h}", "итоговый")
        if not _same(r["полная_М17_табл_3.6"], full):
            bad.append(f"{tag}: полная М17 {r['полная_М17_табл_3.6']} ≠ табл. 3.6 {full} (другая версия ряда)")
        if r["ряд"] == "HAR-J":
            want = cell(tabs["3.2"], str(r["x"]), f"QLIKE H = {fig.h}", "итоговый")
            want = cell(tabs["3.2"], str(r["x"]), f"QLIKE H = {fig.h}", "исправленный") if want is None else want
            if not _same(r["итоговая"], want):
                bad.append(f"{tag}: итоговая {r['итоговая']} ≠ табл. 3.2 {want}")
    return bad + _hybrid_version(fig, rows, tabs)


def _hybrid_version(fig, rows: list, tabs: dict) -> list:
    """Гибрид 3.7–3.9 — та же версия, что в табл. 3.6: подпись версии содержится в объяснении строки таблицы (резерв) либо ряд есть там же."""
    expl = [r["объяснение"] for r in tabs["3.6"] if r["строка"] == "Гибрид" and r["столбец"] == f"H = {fig.h}"]
    expl = expl[0] if expl else ""
    vers = {r["версия"] for r in rows if r["ряд"] == "Гибрид"}
    if len(vers) != 1:
        return [f"{fig.num}: у гибрида версий {len(vers)}"]
    v = vers.pop()
    if "резерв" in expl and v not in expl:
        return [f"{fig.num}: версия гибрида «{v}» не совпадает с табл. 3.6 («{expl}»)"]
    return []


def problems(figs, rows_by_fig: dict, tabs: dict) -> list:
    """Список расхождений; пусто — все числа рисунков равны ячейкам таблиц."""
    bad = []
    for fig in figs:
        rows = rows_by_fig[fig.num]
        if fig.kind == "year":
            bad += _year_problems(fig, rows, tabs)
            continue
        for r in rows:
            for col, field in (("итоговая", "итоговый"), ("воспроизведённая", "воспроизведённый")):
                if not _same(r[col], _expected(fig, r, tabs, field)):
                    bad.append(f"{fig.num} {r['ряд']} x={r['x']}: {col} {r[col]} ≠ таблица {_expected(fig, r, tabs, field)}")
    return bad
