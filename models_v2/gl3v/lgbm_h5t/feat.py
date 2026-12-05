"""Признаки z̃(turn5), z̃(onsh22) и их контроли: определения — `gipotezy_h5_r8/diag/r8feat.py` (импорт без правки), здесь — таблица, подключение по (дата d, бумага), проверки PIT.

Таблица `build`: `r8feat.raw` (панель date ≤ 2021-12-31 и бары M10 begin < 2021-12-31) → `standardize` (PIT z по своей бумаге, ≥ 250 значений, ±4; z̃ — минус среднее по бумагам даты, ≥ 12) → `controls`
(zn_ — z̃ соседней бумаги, zs_ — z̃ своей бумаги на 252 сессии раньше) для двух признаков листа. Кэш — `ZT.parquet` (sha входит в ключ шага, Д5).
Подключение к парам — по ключу (date, ticker) строки d, не по t⁺ (`attach`); пустое остаётся пустым (подстановок нет).
cut — усечение входов по дате (проверка PIT), lead = 1 — МУТАНТ r8feat (признак дня d+1).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5t import spec


def ft():
    """Модуль `r8feat` (определения признаков В17-H5T); импорт по пути, файл не правится."""
    if str(spec.DIAG8) not in sys.path:
        sys.path.insert(0, str(spec.DIAG8))
    import r8feat
    return r8feat


def build(cut: pd.Timestamp | None = None, lead: int = 0) -> pd.DataFrame:
    """Таблица date, ticker, z_*, zt_*, zn_*, zs_* для `spec.NAMES`; строки date ≤ cut (по умолчанию 2021-12-31)."""
    FT = ft()
    cut = FT.K.CUT if cut is None else cut
    if cut >= spec.NEVER or cut > spec.CUT:
        raise SystemExit(f"отказ: граница признаков {cut.date()} позже границы dev {spec.CUT.date()}")
    Z = FT.controls(FT.standardize(FT.raw(cut, lead), spec.NAMES), spec.NAMES)
    if len(Z) and Z["date"].max() > spec.CUT:
        raise SystemExit("отказ: таблица признаков позже границы dev")
    return Z.sort_values(["ticker", "date"]).reset_index(drop=True)


def table(path=spec.ZT, rebuild: bool = False) -> pd.DataFrame:
    """Кэш `ZT.parquet`; нет файла (или rebuild) — пересчёт и запись. Дата позже границы dev — отказ."""
    if rebuild or not path.exists():
        Z = build()
        path.parent.mkdir(parents=True, exist_ok=True)
        Z.to_parquet(path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
    Z = pd.read_parquet(path)
    Z["date"] = pd.to_datetime(Z["date"])
    if Z["date"].max() > spec.CUT or Z.duplicated(["date", "ticker"]).any():
        raise SystemExit("отказ: таблица признаков позже границы dev или с дублями ключа")
    return Z


def attach(pr: pd.DataFrame, Z: pd.DataFrame, cols: list) -> np.ndarray:
    """Матрица (len(pr), len(cols)): значения по ключу (date, ticker) строки пары (дата d, не t⁺); порядок строк pr сохраняется; пустое остаётся пустым."""
    m = pr[["date", "ticker"]].merge(Z[["date", "ticker"] + list(cols)], on=["date", "ticker"], how="left", validate="one_to_one")
    if not ((m["date"].to_numpy() == pr["date"].to_numpy()).all() and (m["ticker"].to_numpy() == pr["ticker"].to_numpy()).all()):
        raise ValueError("подключение признаков изменило порядок или число строк")
    return m[list(cols)].to_numpy(float)


def max_diff(a: pd.DataFrame, b: pd.DataFrame, cols: list) -> float:
    """max |Δ| по столбцам (ключи совпадают); несовпадение пустых значений — inf."""
    if len(a) != len(b) or not (a["date"].to_numpy() == b["date"].to_numpy()).all() or not (a["ticker"].to_numpy() == b["ticker"].to_numpy()).all():
        return float("inf")
    x, y = a[cols].to_numpy(float), b[cols].to_numpy(float)
    if (np.isnan(x) != np.isnan(y)).any():
        return float("inf")
    return float(np.nanmax(np.abs(x - y))) if np.isfinite(x).any() else 0.0


def pit_problems(points: tuple, builder=build) -> dict:
    """{метка: max |Δ|}: реальный код — Δ = 0 на строках d ≤ X при усечении входов после X; мутант `lead=1` — Δ > 0 (должен ловиться). Ошибок нет, если реальный 0 и мутант > 0 везде."""
    full, mfull, res = builder(), builder(lead=1), {}
    cols = [c for c in full.columns if c not in ("date", "ticker")]
    for X in points:
        for tag, F0, lead in (("реальный", full, 0), ("мутант +1 день", mfull, 1)):
            C = builder(X, lead)
            res[f"{tag} {X.date()}"] = max_diff(F0[F0["date"] <= X].reset_index(drop=True), C[C["date"] <= X].reset_index(drop=True), cols)
    return res


def pit_ok(res: dict) -> bool:
    return all(v == 0.0 for k, v in res.items() if k.startswith("реальный")) and all(v > 0 for k, v in res.items() if k.startswith("мутант"))
