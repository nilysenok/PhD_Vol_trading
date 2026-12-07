"""Метрики кандидатов круга в двух чтениях (А — год даты прогноза, каноническое; Б — прежнее) и dev; чтение строк — через пакет (`st30_reestr`). Функции метрик — `st26_metrika` (вызываются).

Два режима: `dev_rows` — только окно dev (якоря 2017–2021, цель ≤ 31.12.2021; ничего позже 2021 не читается и не считается) — для `--suho`; `full_rows` — окно full с целями конца декабря 2025 —
для открытия. `preload` читает строки (без метрик) и проверяет формы и конечность прогноза: после него числа full можно считать, не опасаясь отказа.
"""
from __future__ import annotations

import pandas as pd

from . import st26_metrika as MK, st30_reestr as RE
from .st30_kandidaty import Refusal


def forms_of(r: dict) -> tuple:
    return tuple(RE.package_of(r["stupen"]).forms(r["stupen"], r["h"]))


def stage_forms(cands: list) -> dict:
    """{ступень: формы} — одинаковы на всех её горизонтах (иначе Refusal): попытка — пара (ступень, форма), не (ступень, h, форма)."""
    out: dict = {}
    for r in cands:
        f = forms_of(r)
        if out.setdefault(r["stupen"], f) != f:
            raise Refusal(f"ступень {r['stupen']}: формы различаются по горизонтам")
    return out


def not_ready(cands: list) -> list:
    """Неготовое: «ступень hN: ячеек ok из need» (по пакету; прогнозы не читаются)."""
    bad = []
    for r in cands:
        ok, need = RE.package_of(r["stupen"]).ready(r["stupen"], r["h"])
        if ok != need:
            bad.append(f"{r['stupen']} h{r['h']}: ячеек {ok} из {need}")
    return bad


def preload(cands: list, window: str) -> dict:
    """{(ступень, h): строки окна}; нет строк — Refusal с перечнем; формы без прогноза или с неконечным прогнозом — Refusal. Метрики не считаются."""
    store, bad = {}, []
    for r in cands:
        k = (r["stupen"], r["h"])
        if k in store:
            continue
        pkg = RE.package_of(k[0])
        rows = pkg.rows(k[0], k[1], window)
        if rows is None:
            bad.append(f"{k[0]} h{k[1]}: строки не прочитаны")
            continue
        miss = RE.finite_frames(pkg, k[0], rows, pkg.forms(*k))
        if miss:
            bad.append(f"{k[0]} h{k[1]}: форма {miss} не определена или прогноз не конечен")
        store[k] = rows
    if bad:
        raise Refusal("; ".join(bad))
    return store


def two_readings(pkg: RE.Package, stage: str, rows: pd.DataFrame, forms) -> dict:
    """{форма: {full_a, full_b, t19, dev, n_a, n_b}} — `st26_metrika.metrics_frame` по рядам форм пакета."""
    fr, out = pkg.frames(stage, rows), {}
    for f in forms:
        d = fr[f].copy()
        d["tdate"] = rows["tdate"].to_numpy()
        out[f] = MK.metrics_frame(d)
    return out


def dev_only(pkg: RE.Package, stage: str, rows: pd.DataFrame, forms) -> dict:
    """{форма: М17 dev} по строкам окна dev (чтение Б в нём совпадает с А: цель не позже 2021)."""
    fr, out = pkg.frames(stage, rows), {}
    for f in forms:
        d = fr[f].copy()
        d["tdate"] = rows["tdate"].to_numpy()
        out[f] = MK.mean_qlike(MK.select(d, "B"), MK.YEARS_DEV)
    return out


def dev_rows(cands: list) -> list:
    """Строки dev всех кандидатов и форм: stupen, forma, h, rol, gruppa, konstr, dev."""
    store, out = preload(cands, "dev"), []
    for r in cands:
        pkg = RE.package_of(r["stupen"])
        for f, v in dev_only(pkg, r["stupen"], store[(r["stupen"], r["h"])], forms_of(r)).items():
            out.append({**r, "forma": f, "dev": v})
    return out


def full_rows(cands: list, store: dict) -> list:
    """Строки метрик кандидатов и форм: те же поля, что у `dev_rows`, плюс full_a, full_b, t19, n_a, n_b; dev берётся из окна full (штатно совпадает с `dev_rows` — проверяется отдельно)."""
    out = []
    for r in cands:
        pkg = RE.package_of(r["stupen"])
        for f, m in two_readings(pkg, r["stupen"], store[(r["stupen"], r["h"])], forms_of(r)).items():
            out.append({**r, "forma": f, **m})
    return out


def harj_ref(pkg: RE.Package) -> dict:
    """{h: {dev, full_a, full_b, t19}} самой HAR-J K14 (ряд пакета, чтение А: 2019 — год 2019 ряда)."""
    return {h: MK.metrics_frame(pkg.harj(h)) for h in (1, 5, 22)}
