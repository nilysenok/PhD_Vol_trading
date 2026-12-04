"""Ячейка Т10: усреднение зёрен в общей точке сетки (карточка, запись 04.12.2026 17:50).

Точка (сетка, n_estimators) пары (h, Y) — НЕ выбирается заново: читается из 17 готовых ячеек ступени общего выбора (Т6_5а / Т6_5б / Т6_5в),
у которых она обязана совпадать. Для бумаги: 5 итоговых моделей (зёрна 42–46, строки обучения как у итоговой модели источника) и 5 моделей
«без валидационного года» (обучение настройки). ŷ = среднее ŷ пяти зёрен (в лог-шкале); s²-обуч — дисперсия (ddof = 1) остатков ln RV − средний ŷ
на обучающей части итоговых моделей; s²-вал — то же на валидационном году по среднему прогнозу пяти моделей без него. Зерно 42 обязано
воспроизводить ŷ ячейки источника побитно (проверяется при расчёте). ŷ каждого зерна сохраняется (столбцы yhat_42…yhat_46).
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import xgboost as xgb

from models_v2.gl3v.common import data

from . import cell, store, windows
from .consts import CELLS, EPS, FIXED
from .grid import check_params
from .st5_stages import SEEDS, ST5, cols_of


def train_seed(point: dict, dtr: xgb.DMatrix, rounds: int, n_jobs: int, seed: int) -> xgb.Booster:
    """Как `cell._train`, но с зерном `seed` (при 42 параметры те же, что в ячейках источника)."""
    return xgb.train({**FIXED, **point, "max_depth": int(point["max_depth"]), "nthread": n_jobs, "seed": seed}, dtr, num_boost_round=rounds)


def seed_mean(yhats: list) -> np.ndarray:
    """Среднее ŷ зёрен (лог-шкала, не exp(ŷ)); float32, как ŷ ячеек."""
    return np.mean(np.stack(yhats), axis=0, dtype=np.float64).astype(np.float32)


def common_point(source: str, h: int, year: int, grid: list, root=CELLS) -> tuple:
    """(точка, n) пары (h, Y) из ячеек 17 бумаг ступени `source`; несовпадение у бумаг или с сеткой — ошибка."""
    found = set()
    for t in data.TICKERS:
        _, js = store.paths(source, t, h, year, root)
        meta = json.loads(js.read_text())
        assert (meta["stage"], meta["ticker"], meta["h"], meta["year"]) == (source, t, h, year), f"чужая ячейка {js}"
        assert meta["params"] == grid[meta["point"]], f"сетка источника иная: {js}"
        found.add((int(meta["point"]), int(meta["n_estimators"])))
    if len(found) != 1:
        raise ValueError(f"в ячейках {source} h{h} Y{year} не одна общая точка: {sorted(found)}")
    return found.pop()


def seeds_cell(panel: pd.DataFrame, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, pt: int, n: int,
               n_jobs: int = 1, _test: bool = False):
    """Строки прогноза года Y и мета ячейки Т10 в точке (pt, n). `_test` — n вне 500–2000 допустим (только тесты)."""
    t0 = time.time()
    cols = cols_of(stage, all_cols)
    check_params(grid[pt], None if _test else n)
    df = panel[panel["ticker"] == ticker]
    df = df[df[f"y{h}"].notna()].reset_index(drop=True)
    rv = df[f"y{h}"].to_numpy(dtype=float)
    y = np.log(rv + EPS)
    m = windows.split(df["date"], df[f"tp{h}"], year, None)
    tr, va, fin, te = m["tune_train"], m["tune_val"], m["final_train"], m["test"]
    if not (tr.any() and va.any() and fin.any() and te.any()):
        raise ValueError(f"пустое окно: {stage} {ticker} h{h} Y{year}")
    p = grid[pt]
    dfin, dtr = cell._dm(df[fin], cols, y[fin]), cell._dm(df[tr], cols, y[tr])
    pfin, pva, pte = cell._dm(df[fin], cols), cell._dm(df[va], cols), cell._dm(df[te], cols)
    yfin, yval, yte = [], [], []
    for s in SEEDS:
        b = train_seed(p, dfin, n, n_jobs, s)  # итоговая модель зерна s
        yfin.append(b.predict(pfin, iteration_range=(0, n)))
        yte.append(b.predict(pte, iteration_range=(0, n)))
        bv = train_seed(p, dtr, n, n_jobs, s)  # модель зерна s без валидационного года
        yval.append(bv.predict(pva, iteration_range=(0, n)))
    avg = seed_mean
    s2_tr, s2_val = cell._var(rv[fin], y[fin], avg(yfin)), cell._var(rv[va], y[va], avg(yval))
    out = df.loc[te, ["ticker", "date", f"tp{h}"]].rename(columns={f"tp{h}": "tdate"}).reset_index(drop=True)
    out["rv"], out["y"], out["yhat"] = rv[te], y[te], avg(yte)
    out["s2_tr"], out["s2_val"] = s2_tr, s2_val
    for s, yh in zip(SEEDS, yte):
        out[f"yhat_{s}"] = yh
    meta = {"stage": stage, "ticker": ticker, "h": h, "year": year, "point": pt, "n_estimators": n, "params": p, "common": True,
            "seeds": list(SEEDS), "source": ST5[stage][2], "n_features": len(cols), "n_train_tune": int(tr.sum()), "n_val": int(va.sum()),
            "n_train_final": int(fin.sum()), "n_test": int(te.sum()), "s2_tr": s2_tr, "s2_val": s2_val,
            "qlike_val_best": cell._qlike(rv[va], avg(yval)), "n_jobs": n_jobs, "seconds": round(time.time() - t0, 2)}
    return out, meta


def check_seed42(out: pd.DataFrame, stage: str, ticker: str, h: int, year: int, root=CELLS) -> None:
    """Зерно 42 побитно равно ŷ ячейки источника (та же бумага, h, Y); иначе AssertionError (ячейка не сохраняется)."""
    pq, _ = store.paths(ST5[stage][2], ticker, h, year, root)
    src = pd.read_parquet(pq)
    assert (src["date"].to_numpy() == out["date"].to_numpy()).all(), f"даты источника иные: {pq}"
    assert np.array_equal(src["yhat"].to_numpy(), out["yhat_42"].to_numpy()), f"зерно 42 не совпало с источником: {pq}"


def run_stage_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, root=CELLS, _test: bool = False):
    """Ячейка Т10: точка — из источника (общая для 17 бумаг), расчёт, сверка зерна 42 с источником."""
    pt, n = common_point(ST5[stage][2], h, year, grid, root)
    out, meta = seeds_cell(panel, stage, ticker, h, year, all_cols, grid, pt, n, n_jobs, _test)
    check_seed42(out, stage, ticker, h, year, root)
    meta["seed42_equals_source"] = True
    return out, meta
