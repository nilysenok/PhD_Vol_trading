"""GF175 → КЛ1 → срез на прогнозах ЭТОЙ ЖЕ модели. Валидация 2018: слои PIT внутри 2018. Тест 2019: КЛ1 и вес среза заморожены на 31.12.2018 по пулу 2018 года.

Функции слоёв — импорт: `kal.pit.factor`, `lgbm_t19.calib.frozen_factor`, `lgbm_h5a.layer.slice_stage` (frozen=True: строка 2019 видит ровно пары t⁺ ≤ 2018-12-31).
Пул — строки с датой 2018 года и t⁺ ≤ 31.12.2018 (`guard.check_val`); 2017 (обучение модели) и 2019 (тест) в калибровку не входят.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.kal import pit
from models_v2.gl3v.lgbm_h5a import layer, score as S5
from models_v2.gl3v.lgbm_nht import guard, spec
from models_v2.gl3v.lgbm_t19 import calib

KEYS = ["date", "ticker"]
COLS = ["date", "ticker", "rv", "f", "tp"]


def pool_of(pred: pd.DataFrame) -> pd.DataFrame:
    """Пул калибровки: строки 2018 года с t⁺ ≤ 2018-12-31, по (date, ticker)."""
    d, tp = pd.to_datetime(pred["date"]), pd.to_datetime(pred["tp"])
    pool = pred[(d.dt.year == spec.VAL_YEAR) & (tp <= spec.D_STAR)].sort_values(KEYS, kind="stable").reset_index(drop=True)
    guard.check_val(pool, "пул калибровки")
    return pool[COLS]


def _with_anchor(frame: pd.DataFrame, anchors: pd.DataFrame) -> pd.DataFrame:
    return layer.attach(frame.sort_values(KEYS, kind="stable").reset_index(drop=True), anchors)


def val_frame(pool: pd.DataFrame, anchors: pd.DataFrame) -> pd.DataFrame:
    """Валидация: F = f · КЛ1 (PIT внутри 2018), G — срез с PIT-весом; столбцы date, ticker, rv, f, F, G."""
    pool = pool.assign(F=pool["f"].to_numpy(float) * pit.factor(pool[COLS], "KL1"))
    z = _with_anchor(pool, anchors)
    G, _, _ = layer.slice_stage(z, frozen=False)
    return z.assign(G=G)


def test_frame(pool: pd.DataFrame, test: pd.DataFrame, anchors: pd.DataFrame) -> pd.DataFrame:
    """Тест 2019: множитель КЛ1 и вес среза заморожены на 2018-12-31 по пулу; строки теста — date, ticker, rv, f, F, G, w."""
    guard.check_val(pool, "пул калибровки")
    c = calib.frozen_factor(pool[COLS])
    past = pool.assign(F=pool["f"].to_numpy(float) * pit.factor(pool[COLS], "KL1"), part="pul")
    now = test.assign(F=test["f"].to_numpy(float) * c, part="test")
    z = _with_anchor(pd.concat([past, now[past.columns]], ignore_index=True), anchors)
    G, w, _ = layer.slice_stage(z, frozen=True)
    z = z.assign(G=G, w=w, c=c)
    return z[z["part"] == "test"].reset_index(drop=True)


def m17(frames: list, col: str = "G") -> float:
    """М17: потеря строки — среднее по зёрнам, QLIKE бумаги — среднее по строкам, M17 — среднее по бумагам (`lgbm_h5a.score`)."""
    return S5.m17_frames(frames, col)


def anchors_of(panel: pd.DataFrame) -> pd.DataFrame:
    """m252 по панели (date ≤ 2019-12-30): якорь дня d использует RV по день d включительно."""
    return layer.anchor_m252(panel)


def check_no_future(pool: pd.DataFrame, test: pd.DataFrame) -> None:
    if len(test) and pd.to_datetime(test["date"]).dt.year.nunique() != 1:
        raise guard.GuardError("тест не одного года")
    if np.isin(pool["date"].to_numpy(), test["date"].to_numpy()).any():
        raise guard.GuardError("даты пула и теста пересеклись")
