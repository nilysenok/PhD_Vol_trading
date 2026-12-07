"""Матрица пар h22 с границей `until` (для `--full`: 2026-02-03): тот же код сборки, что `lgbm_h22n.panel.build_matrix` (там граница dev 31.12.2021 зашита), строки позже границы отсекаются при чтении.
Проверка эквивалентности: `build_matrix(root, S.CUT_DEV)` равна `panel.build_matrix(root)` побитно (тест на настоящих данных dev, без строк позже 31.12.2021).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h22a import load
from models_v2.gl3v.lgbm_h22n import panel as PN
from models_v2.gl3v.t3 import core


def read_until(root, rel: str, columns: list, until: pd.Timestamp) -> pd.DataFrame:
    t = ds.dataset(load.src(root, rel, None)).to_table(columns=columns, filter=ds.field("date") <= until.to_pydatetime()).to_pandas()
    t["date"] = pd.to_datetime(t["date"])
    if t["date"].max() > until:
        raise SystemExit(f"отказ: {rel}: дата позже {until.date()}")
    return t


def build_matrix(root, until: pd.Timestamp) -> tuple:
    """(pr, X, y, cols): пары h22 шкалы О с датой и целью не позже until; медиана по датам ≤ 2017-12-31 → inf → 0; цель ln(RV + 1e-10)."""
    fcols = data.feature_cols()
    own = [c for c in fcols if c in data.OWN_FEATURES]
    ext = [c for c in fcols if c not in data.OWN_FEATURES]
    df = read_until(root, PN.DISS_REL, ["date", "ticker", "rv"] + [c for c in fcols if c != "rv"], until)
    pit = read_until(root, PN.PIT_REL, ["date", "ticker"] + ext, until)
    n = len(df)
    df = df[["date", "ticker"] + own].merge(pit, on=["date", "ticker"], how="inner", validate="one_to_one")
    if len(df) != n:
        raise SystemExit("отказ: features_pit_v3 и features_all не совпадают по ключам")
    df = df[(df["date"] <= until) & df["ticker"].isin(data.TICKERS)].sort_values(["ticker", "date"]).reset_index(drop=True)
    df = data._add_targets(df)
    cols = data.feature_names("diss")
    data._median_fill(df, cols)
    pr = data.pairs(df, PN.H, "O").reset_index(drop=True)
    core.assert_no_harj(cols)
    X = np.nan_to_num(pr[cols].to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0)
    if pr["date"].max() > until or pr["tp"].isna().any() or pr["tp"].max() > until:
        raise SystemExit(f"отказ: в парах дата или t⁺ позже {until.date()} либо цель без даты")
    return pr, X, np.log(pr["y"].to_numpy(float) + core.EPS), cols
