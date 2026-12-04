"""H1-1/H1-2/H1-3: таблица четырёх признаков (vol20, vol60, lx, lx5) по ключу (date, ticker) панели dev и подключение к парам.

Группы: VOL — только объём, RNG — только диапазон, BOTH — все четыре (в «+ объём» нет столбцов диапазона и наоборот, класс № 184).
Подключение — по дате d строки (не t⁺, № 164). Таблица пишется один раз (повтор с иным содержимым — отказ).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h1a import guard, rng, vol

GROUPS = {"VOL": ["vol20", "vol60"], "RNG": ["lx", "lx5"], "BOTH": ["vol20", "vol60", "lx", "lx5"]}
ALL = GROUPS["BOTH"]


def build(ext: Path = guard.EXT) -> pd.DataFrame:
    """Все 17 бумаг: (date, ticker, vol20, vol60, lx, lx5), только даты панели dev (≤ 2021-12-30)."""
    panel = data.load("dev", "diss")
    guard.check_dates(panel)
    f = vol.volume_feats(panel)
    parts = []
    for k, t in enumerate(data.TICKERS):
        x = rng.lx_feats(rng.load_bars(ext, t), k)
        parts.append(x.assign(ticker=t))
        print("lx", t, len(x), flush=True)
    out = f.merge(pd.concat(parts, ignore_index=True), on=["date", "ticker"], how="left", validate="one_to_one")
    guard.check_dates(out)
    return out[["date", "ticker"] + ALL].sort_values(["ticker", "date"]).reset_index(drop=True)


def frame_sha(df: pd.DataFrame) -> str:
    h = hashlib.sha256(json.dumps(list(df.columns)).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()


def write_once(df: pd.DataFrame, path: Path) -> str:
    """Запись таблицы признаков; существующий файл с тем же содержимым — не трогается, с иным — FileExistsError."""
    guard.guard_path(path)
    if path.exists():
        if frame_sha(pd.read_parquet(path)) != frame_sha(df):
            raise FileExistsError(f"{path}: иное содержимое, перезапись отказана")
        return frame_sha(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return frame_sha(df)


def attach(pr: pd.DataFrame, F: pd.DataFrame, names: list) -> np.ndarray:
    """Матрица (len(pr), len(names)) признаков строки d пары: ключ — столбец `date` пары (дата признаков), не `tp`."""
    m = pr[["date", "ticker"]].merge(F[["date", "ticker"] + list(names)], on=["date", "ticker"], how="left", validate="many_to_one")
    if len(m) != len(pr):
        raise ValueError("подключение признаков изменило число строк")
    return m[list(names)].to_numpy(float)


def attach_problems(fn) -> list:
    """Известный ответ подключения на синтетике: значение строки d, а не строки t⁺ (№ 164)."""
    d = pd.bdate_range("2019-01-01", periods=5)
    F = pd.DataFrame({"date": d, "ticker": "A", "lx": [1.0, 2.0, 3.0, 4.0, 5.0]})
    pr = pd.DataFrame({"date": d[:4], "ticker": "A", "tp": d[1:]})
    got = fn(pr, F, ["lx"])[:, 0]
    return [] if np.array_equal(got, [1.0, 2.0, 3.0, 4.0]) else [f"строка d: ожидалось 1,2,3,4, получено {got.tolist()}"]


def fingerprint(F: pd.DataFrame, names: list) -> str:
    return frame_sha(F[["date", "ticker"] + list(names)])
