"""Панель dev для обучения h5: те же признаки, цель и пары, что `eng.matrix(5, "pit_med", "full")` для 15 входов F15 (`t3s4.fit.sel_idx`), но строки после 31.12.2021
отсекаются фильтром при чтении parquet (в память не попадают). Файлы — только из data-root; чтение пишется в журнал (проверка `--check-reads`).

Вложение: матрица X15 совпадает с матрицей закрытого пути на dev-строках побитно (проверяется известным ответом GF175: ряд обучения на этой матрице = сохранённому ряду).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h5b import spec
from models_v2.gl3v.t3 import core
from models_v2.gl3v.t3s4 import fit as lf

READS: list = []


def read_filtered(path, columns: list, log: list | None = None) -> pd.DataFrame:
    """Столбцы файла; строки date ≤ 2021-12-31 — фильтр на уровне чтения (строки позже не загружаются); вторая страховка — проверка даты."""
    t = ds.dataset(str(path)).to_table(columns=columns, filter=ds.field("date") <= spec.CUT.to_pydatetime()).to_pandas()
    t["date"] = pd.to_datetime(t["date"])
    if len(t) and t["date"].max() > spec.CUT:
        raise SystemExit(f"отказ: {path}: прочитана дата {t['date'].max().date()} позже {spec.CUT.date()}")
    (READS if log is None else log).append({"file": str(path), "bound": f"date ≤ {spec.CUT.date()}", "rows": int(len(t))})
    return t


def names15() -> tuple:
    """(имена 234 признаков pit_v3, номера и имена 15 входов группы F15 в порядке config.json)."""
    cols = data.feature_names("pit_v3")
    idx = lf.sel_idx(cols, spec.GROUP)
    return cols, idx, [cols[i] for i in idx]


def build_panel(paths: spec.Paths, log: list | None = None) -> pd.DataFrame:
    """Панель 17 бумаг, date ≤ 2021-12-31: date, ticker, rv (факт, `features_all`), 15 входов pit_v3 (rv → rv_pit), цели y{h}, tp{h}. Медиана — по строкам ≤ 2017-12-31 (как `eng.matrix`)."""
    _, _, names = names15()
    pit_cols = ["rv" if c == "rv_pit" else c for c in names]
    df = read_filtered(paths.panel(), ["date", "ticker", "rv"], log)
    pit = read_filtered(paths.pit(), ["date", "ticker"] + pit_cols, log).rename(columns={"rv": "rv_pit"})
    n = len(df)
    df = df.merge(pit, on=["date", "ticker"], how="inner", validate="one_to_one")
    if len(df) != n:
        raise SystemExit("отказ: features_pit_v3 и features_all не совпадают по ключам")
    df = df[(df["date"] <= spec.CUT) & df["ticker"].isin(data.TICKERS)].sort_values(["ticker", "date"]).reset_index(drop=True)
    df = data._add_targets(df)
    data.assert_scope(df, "dev")
    data._median_fill(df, names)
    return df


def build_matrix(panel: pd.DataFrame) -> tuple:
    """(pr, X15, y, names): пары h5 шкалы О, матрица 15 входов (NaN → 0 после медианы, как `eng.matrix`), цель ln(RV + 1e-10); отказ при t⁺ или дате позже 2021-12-31."""
    _, _, names = names15()
    pr = data.pairs(panel, spec.H, "O").reset_index(drop=True)
    guard(pr)
    X = np.nan_to_num(pr[names].to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0)
    return pr, X, np.log(pr["y"].to_numpy(float) + core.EPS), names


def guard(pr: pd.DataFrame) -> None:
    """Отказ, если дата или дата цели строки позже 31.12.2021 (или цель без даты)."""
    if pr["date"].max() > spec.CUT or pr["tp"].isna().any() or pr["tp"].max() > spec.CUT:
        raise SystemExit(f"отказ: в парах дата или t⁺ позже {spec.CUT.date()} либо цель без даты")


def data_sha(paths: spec.Paths) -> str:
    """Хэш входов обучения (Д5): sha256 файлов признаков, параметров json h5 и config.json."""
    h = hashlib.sha256()
    for p in (paths.panel(), paths.pit(), core.PARAMS_DIR / f"params_h{spec.H}.json", data.CONFIG):
        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode())
    return h.hexdigest()
