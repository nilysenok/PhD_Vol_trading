"""R-a: правило V1 (карточка C0 п. 2.1; спецификация — walk_forward_adaptive.py:243-304, код не импортируется).

Вход — три ряда одного горизонта в формате сохранённых прогнозов: date, ticker, rv_actual, rv_pred
(HAR-J, XGBoost, LightGBM). Шаг Y выбирает ML и один общий вес w по пулу валидации (год Y-1).
Варианты (R, F0, F1, F3) отличаются только источником валидации, очисткой и шагом 2017.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GRID = np.arange(0, 0.61, 0.01)  # сетка w_HAR 0…0,60 шаг 0,01
W_LO, W_HI, W_DEFAULT = 0.05, 0.55, 0.20
MODELS = ("har", "xgboost", "lightgbm")


def qpool(y, f) -> float:
    """QLIKE пула строк как в диссертации: маска rv > 1e-12 и конечность, прогноз зажат снизу 1e-10."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    m = (y > 1e-12) & np.isfinite(y) & np.isfinite(f)
    r = y[m] / np.clip(f[m], 1e-10, None)
    return float(np.mean(r - np.log(r) - 1))


def align3(har: pd.DataFrame, xgb: pd.DataFrame, lgb: pd.DataFrame) -> pd.DataFrame:
    """Пересечение ключей трёх рядов -> столбцы y, har, xgboost, lightgbm (индекс date, ticker)."""
    out = None
    for name, d in zip(MODELS, (har, xgb, lgb)):
        x = d.set_index(["date", "ticker"])
        x = x.rename(columns={"rv_pred": name})
        x = x.astype({c: "float64" for c in x.columns})  # XGBoost хранится float32: считаем в float64, как оригинал
        cols = [name] if out is not None else ["rv_actual", name]
        out = x[cols] if out is None else out.join(x[cols], how="inner")
    return out.rename(columns={"rv_actual": "y"})


def choose(v: pd.DataFrame):
    """Выбор ML и w по пулу валидации v (align3). Возвращает (имя ML, w, метод)."""
    y = v["y"].values
    ml = "xgboost" if qpool(y, v["xgboost"].values) < qpool(y, v["lightgbm"].values) else "lightgbm"
    mlv, har = v[ml].values, v["har"].values
    best_w, best_q = 0.0, qpool(y, mlv)
    for w in GRID:
        q = qpool(y, np.clip(w * har + (1 - w) * mlv, 1e-10, None))
        if q < best_q:
            best_q, best_w = q, w
    method = "val_grid"
    if best_w == 0:
        ih = 1.0 / (qpool(y, har) + 1e-10)
        im = 1.0 / (qpool(y, mlv) + 1e-10)
        best_w, method = ih / (ih + im), "inverse_qlike"
    return ml, float(np.clip(best_w, W_LO, W_HI)), method


def blend(t: pd.DataFrame, ml: str, w: float) -> np.ndarray:
    """Прогноз шага: clip(w·HAR + (1−w)·ML; 1e-10). ml == 'mean' — среднее XGBoost и LightGBM (вариант F1)."""
    base = 0.5 * (t["xgboost"].values + t["lightgbm"].values) if ml == "mean" else t[ml].values
    return np.clip(w * t["har"].values + (1 - w) * base, 1e-10, None)


def purge(v: pd.DataFrame, tp: pd.Series, year: int) -> pd.DataFrame:
    """Очистка перекрытия: строки валидации с датой цели t⁺ > 31.12.year исключаются (tp индексирован как v)."""
    keep = tp.reindex(v.index) <= pd.Timestamp(year, 12, 31)
    return v[keep.fillna(False).values]


def run(test: dict, val: dict, *, tp=None, default="lookahead") -> tuple:
    """Шаги V1.

    test[Y] — align3 теста года Y; val[Y] — align3 валидации шага Y или None (нет валидации).
    tp — Series t⁺ (индекс date, ticker): если задан, валидация очищается (границей 31.12.(Y−1)).
    default — шаг без валидации: 'lookahead' (как в коде: ML по тесту, w = 0,20) или 'mean' (F1: среднее ML, w = 0,20).
    Возвращает (прогнозы date, ticker, rv, f; журнал шагов Y, ml, w, метод, n_val).
    """
    rows, log = [], []
    for Y in sorted(test):
        t, v = test[Y], val.get(Y)
        if v is not None and tp is not None:
            v = purge(v, tp, Y - 1)
        if v is not None and len(v):
            ml, w, method = choose(v)
        elif default == "mean":
            ml, w, method = "mean", W_DEFAULT, "default_mean"
        else:
            ml = "xgboost" if qpool(t["y"], t["xgboost"]) < qpool(t["y"], t["lightgbm"]) else "lightgbm"
            w, method = W_DEFAULT, "default"
        f = pd.DataFrame({"rv": t["y"].values, "f": blend(t, ml, w)}, index=t.index).reset_index()
        rows.append(f)
        log.append((Y, ml, w, method, 0 if v is None else len(v)))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(log, columns=["year", "ml", "w", "method", "n_val"])
