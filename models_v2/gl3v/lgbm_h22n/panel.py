"""Панель dev для обучения членов: те же признаки, цель и пары, что `t3.c2core.matrix2(22, "mix_med", "ln", "dev")`, но строки после 31.12.2021
отсекаются фильтром при чтении parquet (в память не попадают). Файлы — только из data-root; запрещённые имена и отсутствующий вход — отказ.

Вложение: матрица совпадает с матрицей закрытого пути побитно (проверяется известным ответом F3: ряд обучения на этой матрице = сохранённому ряду).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h22a import load
from models_v2.gl3v.t3 import core

CUT = load.CUT  # 2021-12-31
DISS_REL = "moex_volatility/data/features/features_all.parquet"
PIT_REL = "data/regen/features_pit_v3.parquet"
H = 22


def read_filtered(root, rel: str, columns: list, log: list | None) -> pd.DataFrame:
    """Столбцы файла внутри data-root; строки date ≤ 31.12.2021 — фильтр на уровне чтения (строки позже не загружаются)."""
    t = ds.dataset(load.src(root, rel, log)).to_table(columns=columns, filter=ds.field("date") <= CUT.to_pydatetime()).to_pandas()
    t["date"] = pd.to_datetime(t["date"])
    if t["date"].max() > CUT:
        raise SystemExit(f"отказ: {rel}: дата позже {CUT.date()}")
    return t


def build_panel(root, log: list | None = None) -> pd.DataFrame:
    """Панель шкалы О, набор `mix` (23 собственных признака диссертации из features_all + 211 внешних из features_pit_v3), даты ≤ 31.12.2021, с целями."""
    fcols = data.feature_cols()
    own = [c for c in fcols if c in data.OWN_FEATURES]
    ext = [c for c in fcols if c not in data.OWN_FEATURES]
    df = read_filtered(root, DISS_REL, ["date", "ticker", "rv"] + [c for c in fcols if c != "rv"], log)
    pit = read_filtered(root, PIT_REL, ["date", "ticker"] + ext, log)
    n = len(df)
    df = df[["date", "ticker"] + own].merge(pit, on=["date", "ticker"], how="inner", validate="one_to_one")
    if len(df) != n:
        raise SystemExit("отказ: features_pit_v3 и features_all не совпадают по ключам")
    df = df[(df["date"] <= CUT) & df["ticker"].isin(data.TICKERS)].sort_values(["ticker", "date"]).reset_index(drop=True)
    df = data._add_targets(df)
    data.assert_scope(df, "dev")
    return df


def build_matrix(root, log: list | None = None) -> tuple:
    """(pr, X, y, cols): пары h22 шкалы О, матрица признаков (медиана обучающей части ≤ 2017-12-31 → inf → 0), цель ln(RV + 1e-10)."""
    panel = build_panel(root, log)
    cols = data.feature_names("diss")
    data._median_fill(panel, cols)
    pr = data.pairs(panel, H, "O").reset_index(drop=True)
    core.assert_no_harj(cols)
    X = np.nan_to_num(pr[cols].to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0)
    guard(pr)
    return pr, X, np.log(pr["y"].to_numpy(float) + core.EPS), cols


def guard(pr: pd.DataFrame) -> None:
    """Отказ, если дата или дата цели строки позже 31.12.2021 (или цель без даты)."""
    if pr["date"].max() > CUT or pr["tp"].isna().any() or pr["tp"].max() > CUT:
        raise SystemExit(f"отказ: в парах дата или t⁺ позже {CUT.date()} либо цель без даты")


def data_sha(root) -> str:
    """Хэш входов обучения (Д5): sha256 двух файлов признаков и параметров json h22."""
    h = hashlib.sha256()
    for p in (Path(root) / DISS_REL, Path(root) / PIT_REL, core.PARAMS_DIR / f"params_h{H}.json", data.CONFIG):
        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode())
    return h.hexdigest()
