"""Три кандидата В22-CHLEN: ОДИН сохранённый ряд на кандидата (основная строка прежнего листа), файлы шагов и их sha256, покрытие кадра dev.

H22-93 — `H40` (F3 по тикерам, лист В15-H22T, `lgbm_h22t.rjady`); H22-94 — `Fa` (F3 с HAR-опорой, лист В15-H22H, `lgbm_h22h.store`); H22-95 — `S0-1` (чистая S0, 214 признаков, лист В15-S0, `lgbm_s0.fit`).
Читаются только 15 файлов шагов (3 зерна × 5 лет, dev) на кандидата: загрузчики пакетов-авторов (ключ Д5 = код + входы + конфигурация) — без правки. Обучений нет. Все числа — только dev.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22e import define as DE
from models_v2.gl3v.lgbm_h22h import store as HS
from models_v2.gl3v.lgbm_h22n import ens
from models_v2.gl3v.lgbm_h22t import rjady
from models_v2.gl3v.lgbm_s0 import fit as S0F

CANDS = {"H22-93": ("H40", "F3 по тикерам (17 моделей на шаг, лист В15-H22T, карточка H22-40)"),
         "H22-94": ("Fa", "F3 с HAR-опорой своей бумаги (init_score, лист В15-H22H, карточка H22-45)"),
         "H22-95": ("S0-1", "чистая S0 dart, 214 признаков (лист В15-S0, карточка S0-1)")}


def step_paths(series: str, root) -> list:
    """[(зерно, год, путь parquet)] 15 файлов ряда с текущим ключом (код + входы + конфигурация)."""
    out = []
    for s in DE.SEEDS:
        for Y in DE.YEARS:
            if series == "H40":
                p = rjady.path_of("H40", s, Y, rjady.full_key("H40", s, Y, rjady.data_sha(root), rjady.code_sha()), "parquet")
            elif series == "Fa":
                p = HS.path_of("Fa", s, Y, HS.key_of("Fa", s, Y, HS.data_sha(root), HS.code_sha()), "parquet")
            elif series == "S0-1":
                _, names = S0F.columns(root, "S0-1")
                p = S0F.path_of("S0-1", 22, s, Y, "P", S0F.key_of("S0-1", 22, s, Y, "P", names, S0F.data_sha(root), S0F.code_sha()), "parquet")
            else:
                raise ValueError(f"неизвестный ряд {series!r}")
            out.append((s, Y, Path(p)))
    return out


def manifest(series: str, root) -> pd.DataFrame:
    """Файлы ряда: имя, sha256, размер; последняя строка — общий sha (sha256 от склейки sha файлов по порядку зёрен и лет). Нет файла — отказ."""
    rows = []
    for s, Y, p in step_paths(series, root):
        if not p.exists():
            raise SystemExit(f"отказ: нет файла шага {series} seed={s} год {Y}: {p.name}")
        if any(w in p.name for w in DE.FORBIDDEN):
            raise ValueError(f"отказ: запрещённое имя файла {p.name}")
        rows.append({"ряд": series, "зерно": s, "год": Y, "файл": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "байт": p.stat().st_size})
    whole = hashlib.sha256("".join(r["sha256"] for r in rows).encode()).hexdigest()
    return pd.DataFrame(rows + [{"ряд": series, "зерно": "все", "год": "все", "файл": f"{len(rows)} файлов", "sha256": whole, "байт": sum(r["байт"] for r in rows)}])


def frames(series: str, root) -> dict:
    """{зерно: кадр date, ticker, rv, f} ряда (загрузчик пакета-автора: ключ, отсечка даты ≤ 2021-12-31)."""
    if series == "H40":
        fr, _ = rjady.load_kind("H40", root)
    elif series == "Fa":
        fr, _ = HS.load_member("Fa", root)
    elif series == "S0-1":
        fr, _ = S0F.load(root, "S0-1", 22, "P")
    else:
        raise ValueError(f"неизвестный ряд {series!r}")
    return {s: fr[s][["date", "ticker", "rv", "f"]].reset_index(drop=True) for s in DE.SEEDS}


def coverage(D: pd.DataFrame, fr: pd.DataFrame) -> dict:
    """Покрытие кадра dev рядом: строк у ряда, строк кадра, кадр без ряда, ряд вне кадра, дубли ключей, нечисловой прогноз, max дата ряда, расхождение факта RV на общих ключах."""
    idx = pd.MultiIndex.from_frame(D[["date", "ticker"]])
    sidx = pd.MultiIndex.from_frame(fr[["date", "ticker"]])
    s = fr.drop_duplicates(["date", "ticker"]).set_index(["date", "ticker"])
    common = idx.isin(sidx)
    rv = s["rv"].reindex(idx).to_numpy()
    return {"строк_ряда": len(fr), "строк_кадра": len(D), "кадр_без_ряда": int((~common).sum()), "ряд_вне_кадра": int((~sidx.isin(idx)).sum()), "дубли_ключей": int(sidx.duplicated().sum()),
            "нечисловой_прогноз": int((~np.isfinite(fr["f"].to_numpy(float))).sum()), "max_дата_ряда": str(pd.to_datetime(fr["date"]).max().date()),
            "расхождение_rv": float(np.nanmax(np.abs(rv[common] / D["rv"].to_numpy()[common] - 1.0))) if common.any() else float("nan")}


def aligned(D: pd.DataFrame, frs: dict) -> tuple:
    """(ряд кандидата — среднее ln по зёрнам; {зерно: ряд}) на ключах кадра dev. Покрытие обязано быть полным: расхождение — отказ с числами (молча не заполняется)."""
    for s, fr in frs.items():
        c = coverage(D, fr)
        if c["кадр_без_ряда"] or c["ряд_вне_кадра"] or c["дубли_ключей"] or c["нечисловой_прогноз"] or c["расхождение_rv"] > 1e-12:
            raise SystemExit(f"отказ: покрытие ряда зерна {s} не совпало с кадром dev: {c}")
    xs = {s: ens.align(D, fr) for s, fr in frs.items()}
    return ens.geo(list(xs.values())), xs
