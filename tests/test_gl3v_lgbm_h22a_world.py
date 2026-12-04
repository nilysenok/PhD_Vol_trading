"""Лист В2-H22A: синтетический мир (панель RV и «сохранённые ряды» в tmp_path) для тестов слоёв. Сам мир — три проверки здравого смысла.

Мир: ln RV(i,t) = mu_i + a_t + 0,35·e; прогноз знает рынок a_t, относительный уровень mu_i — слабо (наклон 0,3) и с шумом, смещён вниз на 0,25.
Слой «срез → пол» на таком мире обязан помогать; якорь соседней бумаги (другое mu) — нет.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import load

T = 1900  # 2014-06 … 2021-09: покрывает годы 2017–2021 правила R2
H = 22
NOISE = 0.15  # шум прогноза зерна
FIRST = 300 # первая оцениваемая сессия: к ней у якорей уже ≥ 126 наблюдений
DATES = pd.bdate_range("2014-06-02", periods=T)


def make_panel(seed: int = 0, corrupt_from: int | None = None) -> tuple:
    """(панель date,ticker,rv; ln-среднее рынка a_t; mu_i). corrupt_from — сессия, начиная с которой RV умножается на 7 (порча после d)."""
    rng = np.random.default_rng(seed)
    mu = rng.normal(0, 0.5, len(load.TICKERS))
    a = np.cumsum(rng.normal(0, 0.05, T)) * 0.5
    ln = mu[None, :] + a[:, None] + 0.35 * rng.normal(size=(T, len(load.TICKERS)))
    rv = np.exp(ln - 8.0)
    if corrupt_from is not None:
        rv[corrupt_from:] *= 7.0
    P = pd.DataFrame({"date": np.repeat(DATES, len(load.TICKERS)), "ticker": list(load.TICKERS) * T, "rv": rv.ravel()})
    return P, a, mu


def forecasts(a: np.ndarray, mu: np.ndarray, seed: int, shrink: float = 1.0) -> np.ndarray:
    """ln прогноза (T × 17) по ЧИСТЫМ данным: рынок + 0,3·mu + шум зерна − 0,25."""
    rng = np.random.default_rng(100 + seed)
    return shrink * (a[:, None] + 0.3 * mu[None, :] - 8.0 - 0.25 + NOISE * rng.normal(size=(T, len(load.TICKERS))))


def series_frame(P: pd.DataFrame, lf: np.ndarray) -> pd.DataFrame:
    """Ряд (date, ticker, rv = цель на t+22, f) для сессий FIRST … T−23."""
    rv = P["rv"].to_numpy().reshape(T, -1)
    idx = np.arange(FIRST, T - H)
    return pd.DataFrame({"date": np.repeat(DATES[idx], rv.shape[1]), "ticker": list(load.TICKERS) * len(idx), "rv": rv[idx + H].ravel(), "f": np.exp(lf[idx]).ravel()})


def write_world(root: Path, seed: int = 0, corrupt_from: int | None = None, extra_row_2022: bool = False) -> Path:
    """Пишет в root панель и ряды F3, NOES×3, M22×3, S10av по путям, которые читает `load.build_frame`. Прогнозы — от чистого мира."""
    clean, a, mu = make_panel(seed)
    P = make_panel(seed, corrupt_from)[0]
    (root / "moex_volatility/data/features").mkdir(parents=True, exist_ok=True)
    (root / load.T3).mkdir(parents=True, exist_ok=True)
    P.to_parquet(root / load.PANEL, index=False)
    noes = {s: forecasts(a, mu, s) for s in load.SEEDS}
    geo = lambda xs: np.mean(xs, axis=0)  # noqa: E731
    out = {"T3c3.F3.h22.s0": geo(list(noes.values())), "T3c7.S10av.h22.s0": geo(list(noes.values()) + [forecasts(a, mu, 9)])}
    for s in load.SEEDS:
        out[f"T3c3.NOES.h22.s{s}"] = noes[s]
        out[f"T3c11.M22.h22.s{s}"] = noes[s] + 0.2
    for name, lf in out.items():
        df = series_frame(P, lf)
        if extra_row_2022 and name == "T3c3.F3.h22.s0":
            df = pd.concat([df, df.iloc[[0]].assign(date=pd.Timestamp("2022-01-10"))], ignore_index=True)
        df.to_parquet(root / load.T3 / f"{name}.parquet", index=False)
    return root


def test_world_files_have_expected_shape(tmp_path):
    write_world(tmp_path)
    df = pd.read_parquet(tmp_path / load.T3 / "T3c3.F3.h22.s0.parquet")
    assert len(df) == (T - H - FIRST) * 17 and df["date"].max() < pd.Timestamp("2021-12-31")


def test_world_forecast_does_not_depend_on_corruption(tmp_path):
    write_world(tmp_path / "a")
    write_world(tmp_path / "b", corrupt_from=1300)
    fa = pd.read_parquet(tmp_path / "a" / load.T3 / "T3c3.F3.h22.s0.parquet")
    fb = pd.read_parquet(tmp_path / "b" / load.T3 / "T3c3.F3.h22.s0.parquet")
    assert np.array_equal(fa["f"].to_numpy(), fb["f"].to_numpy()) and not np.allclose(fa["rv"], fb["rv"])


def test_world_is_deterministic(tmp_path):
    write_world(tmp_path / "a")
    write_world(tmp_path / "b")
    a = pd.read_parquet(tmp_path / "a" / load.PANEL)
    b = pd.read_parquet(tmp_path / "b" / load.PANEL)
    assert a.equals(b)
