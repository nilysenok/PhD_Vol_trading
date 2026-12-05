"""Матрица обучения окна (dev | full): те же файлы, признаки, медианы, пары и цель, что `lgbm_h22n.panel.build_matrix` (dev), но граница окна — параметр. Предикат даты — при чтении parquet:
строка позже границы окна в память не попадает (dev — 2021-12-31; full — 2026-02-27, последняя дата панели `data.CUT["full"]`); вторая страховка — отказ, если после чтения дата или t⁺ за границей
либо ≥ 2026-03-02. Шаги full обучаются на этой матрице теми же `lgbm_h22bag.train.fit_one`, что и dev; `--dev-equal` сверяет её dev-вариант с матрицей листа В17-BAG побитно.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h22a import load
from models_v2.gl3v.lgbm_h22bagf import window as W
from models_v2.gl3v.lgbm_h22n import panel as PN
from models_v2.gl3v.t3 import core


def read_filtered(root, rel: str, columns: list, cut: pd.Timestamp, log: list | None) -> pd.DataFrame:
    """Столбцы файла внутри data-root; строки с датой > cut — фильтр на уровне чтения."""
    t = ds.dataset(load.src(root, rel, log)).to_table(columns=columns, filter=ds.field("date") <= cut.to_pydatetime()).to_pandas()
    t["date"] = pd.to_datetime(t["date"])
    if len(t) and (t["date"].max() > cut or t["date"].max() >= W.LIMIT):
        raise SystemExit(f"отказ: {rel}: дата позже {cut.date()} (или ≥ {W.LIMIT.date()})")
    return t


def build_panel(root, win: str, log: list | None = None) -> pd.DataFrame:
    """Панель шкалы О, набор `mix` (23 собственных + 211 внешних признаков), даты ≤ границы окна, с целями; как `PN.build_panel`."""
    cut = W.CUTS[win]
    fcols = data.feature_cols()
    own = [c for c in fcols if c in data.OWN_FEATURES]
    ext = [c for c in fcols if c not in data.OWN_FEATURES]
    df = read_filtered(root, PN.DISS_REL, ["date", "ticker", "rv"] + [c for c in fcols if c != "rv"], cut, log)
    pit = read_filtered(root, PN.PIT_REL, ["date", "ticker"] + ext, cut, log)
    n = len(df)
    df = df[["date", "ticker"] + own].merge(pit, on=["date", "ticker"], how="inner", validate="one_to_one")
    if len(df) != n:
        raise SystemExit("отказ: features_pit_v3 и features_all не совпадают по ключам")
    df = df[(df["date"] <= cut) & df["ticker"].isin(data.TICKERS)].sort_values(["ticker", "date"]).reset_index(drop=True)
    df = data._add_targets(df)
    data.assert_scope(df, win)
    return df


def check_window(pr: pd.DataFrame, win: str) -> None:
    """Отказ, если дата или дата цели пары позже границы окна (или ≥ 2026-03-02), либо у пары нет даты цели."""
    cut = W.CUTS[win]
    if pr["date"].max() > cut or pr["tp"].isna().any() or pr["tp"].max() > cut or max(pr["date"].max(), pr["tp"].max()) >= W.LIMIT:
        raise SystemExit(f"отказ: в парах дата или t⁺ позже {cut.date()} либо цель без даты")


def build_matrix(root, win: str, log: list | None = None) -> tuple:
    """(pr, X, y, cols): пары h22 шкалы О, матрица признаков (медиана обучающей части ≤ 2017-12-31 → inf → 0), цель ln(RV + 1e-10)."""
    panel = build_panel(root, win, log)
    cols = data.feature_names("diss")
    data._median_fill(panel, cols)
    pr = data.pairs(panel, PN.H, "O").reset_index(drop=True)
    core.assert_no_harj(cols)
    X = np.nan_to_num(pr[cols].to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0)
    check_window(pr, win)
    return pr, X, np.log(pr["y"].to_numpy(float) + core.EPS), cols


def same_as_dev_matrix(root, m: tuple) -> bool:
    """Побитно ли dev-вариант `m` равен матрице листа В17-BAG (`lgbm_h22n.panel.build_matrix`): ключи, цель, t⁺, признаки."""
    pr, X, y, cols = m
    q, Xq, yq, colsq = PN.build_matrix(root)
    keys = ["date", "ticker", "tp", "y"]
    return bool(list(cols) == list(colsq) and pr[keys].equals(q[keys]) and np.array_equal(X, Xq) and np.array_equal(y, yq))
