"""Замороженные слои круга 3 (`T19_P.json`, `T19_P.parquet`): множитель КЛ1 и вес среза по зёрнам — читаются из файлов, не оцениваются.

У модели «по 2018 год» нет вневыборочных прогнозов 2018 года, а цели 2019 года для калибровки запрещены, поэтому слои берутся готовыми: F = f · c, ln G — срез `lgbm_h22a.layers.xs` с постоянным весом w.
Из `T19_P.parquet` читаются ТОЛЬКО столбцы `seed`, `w` (проекция при чтении): цели 2019 года (`rv`) этим файлом не открываются.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import layers as Ly
from models_v2.gl3v.lgbm_h5a import layer
from models_v2.gl3v.lgbm_nht6 import spec

KEYS = ["date", "ticker"]


def read_frozen(json_path: Path | None = None, pq_path: Path | None = None) -> dict:
    """{зерно: (множитель КЛ1, вес среза)}; вес обязан быть одним числом на зерно, множитель — конечным положительным."""
    js = json.loads(Path(json_path or spec.FROZEN_JSON).read_text(encoding="utf-8"))
    w = pd.read_parquet(pq_path or spec.FROZEN_PQ, columns=["seed", "w"])
    out = {}
    for s in spec.SEEDS:
        c = float(js["kl1_c_and_n_fit"][str(s)][0])
        ws = w.loc[w["seed"] == s, "w"].unique()
        if len(ws) != 1 or not (np.isfinite(c) and c > 0) or not (0 <= ws[0] <= 1):
            raise ValueError(f"замороженные слои зерна {s}: c = {c!r}, w = {ws!r}")
        out[s] = (c, float(ws[0]))
    return out


def apply(test: pd.DataFrame, c: float, w: float, anchors: pd.DataFrame) -> pd.DataFrame:
    """Строки теста (date, ticker, tp, rv, f) → + `F_kl1` = f · c и `G` = срез с весом w по якорю m252 даты; порядок строк — (date, ticker)."""
    z = test.sort_values(KEYS, kind="stable").reset_index(drop=True)
    z = layer.attach(z.assign(F=z["f"].to_numpy(float) * c), anchors)
    with np.errstate(invalid="ignore", divide="ignore"):
        la = np.log(z["m252"].to_numpy(float))
    G = Ly.xs(z["F"].to_numpy(float), la, w, Ly.Dates(z["date"].to_numpy("datetime64[ns]")))
    return z.rename(columns={"F": "F_kl1"}).assign(G=G, w=w, c=c)
