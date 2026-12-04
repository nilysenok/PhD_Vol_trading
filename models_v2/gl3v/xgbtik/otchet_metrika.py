"""Метрики пары (ступень, форма) для отчёта круга: dev, full, D1, 2019, М16 без IRAO, по бумагам, по годам; коридор ±5 %.

Окна (карточка п. 0.8): dev — цель t⁺ ≤ 31.12.2021; full — даты прогноза 2017–2025 с известной целью до 31.12.2025; 2019 — даты
прогноза 2019 года (по дате t, не по t⁺). Строки без цели (rv или tdate пусты) и с целью после 31.12.2025 не входят.
Читает прогнозы только `read_rows` — вызывать после решения владельца об открытии (`otchet_run --otkryt`); сухой режим — `dev_only`.
Файлы ocenka.py, cell.py и др. не меняются: здесь только вызовы `ocenka.read_stage` и `ocenka.form_frames`.
"""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import evalq, m17

from . import ocenka
from .consts import HORIZONS

FORMS = ocenka.FORMS
TEST_YEAR = 2019
YEARS_FULL = tuple(range(2017, 2026))
YEARS_DEV = tuple(range(2017, 2022))
TMAX_FULL = pd.Timestamp("2025-12-31")
TMAX_DEV = pd.Timestamp("2021-12-31")
BAND = 0.05
WINDOWS = ("full", "test2019")


def load_targets(path: Path) -> dict:
    """TSELI.csv (id, h, value) -> {(окно, h): цель}; окна full и test2019."""
    with open(path, newline="") as f:
        return {(r["id"], int(r["h"])): float(r["value"]) for r in csv.DictReader(f)}


def otkl(fact: float, target: float) -> float:
    """Отклонение от цели: факт / цель − 1 (доля, со знаком)."""
    return fact / target - 1.0


def in_band(fact: float, target: float, band: float = BAND) -> bool:
    """Двусторонний коридор: |факт / цель − 1| ≤ 5 % (граница включена; округление гасит шум float на ровно 5 %)."""
    return round(abs(otkl(fact, target)), 12) <= band


def clean(rows: pd.DataFrame, tmax: pd.Timestamp) -> pd.DataFrame:
    """Строки с известной целью (rv и tdate заданы) и целью не позже tmax."""
    ok = rows["rv"].notna() & rows["tdate"].notna() & (rows["tdate"] <= tmax)
    return rows[ok].reset_index(drop=True)


def read_rows(stage: str, h: int, root, years=YEARS_FULL, tmax=TMAX_FULL, strict: bool = True) -> pd.DataFrame | None:
    """Прогнозы ступени и h за якоря `years` (None — окно неполно), очищенные `clean`.

    `strict=False` (st6_forms включён): неполные остатки Т2в не делают ступень «не готовой» — строки без s2_v, форма T2v не строится."""
    kw = {} if strict or not getattr(ocenka.read_stage, "_st6", False) else {"strict": False}
    rows = ocenka.read_stage(stage, h, years, tmax, root, **kw)
    return None if rows is None else clean(rows, tmax)


def _frames(fr: dict, forms) -> dict:
    """Формы, открытые для пары (ступень, форма) по POPYTKI.csv (None — все формы `FORMS`): неоткрытая форма не считается."""
    return fr if forms is None else {f: fr[f] for f in forms}


def dev_only(rows: pd.DataFrame, forms=None) -> dict:
    """М17 dev по формам (строки с t⁺ ≤ 31.12.2021, годы 2017–2021) — как `ocenka --okno dev`; после 2021 ничего не считает."""
    d = clean(rows, TMAX_DEV)
    fr = _frames(ocenka.form_frames(d), forms)
    L = evalq.align(fr)
    return {f: float(m17.m17(m17.per_ticker(L, [f], YEARS_DEV))[f]) for f in fr}


def pair_metrics(rows: pd.DataFrame, forms=None) -> dict:
    """Метрики ступени и h по формам из очищенных строк окна full (якоря 2017–2025): dev, full, d1, t19, М16, бумаги, годы."""
    dev = dev_only(rows, forms)
    fr = _frames(ocenka.form_frames(rows), forms)
    L = evalq.align(fr)
    out = {}
    for f in fr:
        T, T19 = m17.per_ticker(L, [f], YEARS_FULL)[f], m17.per_ticker(L, [f], [TEST_YEAR])[f]
        yr, _ = m17.m17_by_year(L, [f], YEARS_FULL)
        out[f] = {"dev": dev[f], "full": float(m17.m17(T.to_frame())[f]),
                  "d1": float(evalq.d1(L, [f], YEARS_FULL)[f]), "t19": float(m17.m17(T19.to_frame())[f]),
                  "m16_full": float(T.drop(index="IRAO").mean()), "m16_t19": float(T19.drop(index="IRAO").mean()),
                  "tik_full": T, "tik_t19": T19, "pool": evalq.by_year(L, [f])[f], "m17y": yr[f]}
    return out


def evaluate(stages: list, root, log=print, forms_by_stage=None) -> dict:
    """{(ступень, форма): {h: метрики}} — читает прогнозы окна full; неполную ступень не принимает (ValueError).

    `forms_by_stage` — {ступень: формы, открытые по POPYTKI.csv}; без него — все формы `FORMS`."""
    res: dict = {}
    for st in stages:
        for h in HORIZONS:
            forms = None if forms_by_stage is None else forms_by_stage[st]
            rows = read_rows(st, h, root, strict=forms is None or "T2v" in forms)  # остатки Т2в нужны, только если пара (ступень, T2v) открыта
            if rows is None:
                raise ValueError(f"{st} h{h}: ячейки не готовы (или остатки Т2в, если пара (ступень, T2v) открыта)")
            for f, m in pair_metrics(rows, forms).items():
                res.setdefault((st, f), {})[h] = m
            log(f"{st} h{h}: посчитано")
    return res
