"""Лист В5-H22C: синтетический мир (панель RV, «сохранённые ряды», календарь) в tmp_path для тестов слоёв потолка и календаря.

Мир: ln RV(i,t) = mu_i + a_t + 0,35·e − 8. Рынок a_t: медленное блуждание + два всплеска (+1,6 на 40 сессий, индексы 1000 и 1500) + четверги +0,4 (известный заранее календарный эффект).
Прогноз знает рынок с УДЕРЖАНИЕМ: максимум a за 40 сессий (после всплеска держит высоко дольше, чем он живёт) — слой «потолок после затухания» обязан помогать;
календарный эффект прогноз не знает — слой «календарь» обязан помогать. Сам мир — три проверки здравого смысла.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import load

T, H, FIRST = 1900, 22, 300
DATES = pd.bdate_range("2014-06-02", periods=T)
SPIKES = (1000, 1500)
D0 = 1700  # порча RV с этой сессии: строки с датой раньше обязаны остаться прежними


def make_panel(seed: int = 0, corrupt_from: int | None = None) -> tuple:
    """(панель date, ticker, rv; рынок a_t; mu_i). corrupt_from — сессия, начиная с которой RV умножается на 7."""
    rng = np.random.default_rng(seed)
    mu = rng.normal(0, 0.5, len(load.TICKERS))
    a = np.cumsum(rng.normal(0, 0.03, T)) * 0.5
    for s in SPIKES:
        a[s:s + 40] += 1.6  # всплеск живёт 40 сессий — дольше горизонта 22
    a = a + 0.4 * (DATES.dayofweek == 3)
    rv = np.exp(mu[None, :] + a[:, None] + 0.35 * rng.normal(size=(T, len(mu))) - 8.0)
    if corrupt_from is not None:
        rv[corrupt_from:] *= 7.0
    P = pd.DataFrame({"date": np.repeat(DATES, len(mu)), "ticker": list(load.TICKERS) * T, "rv": rv.ravel()})
    return P, a, mu


def forecast(a: np.ndarray, mu: np.ndarray, seed: int) -> np.ndarray:
    """ln прогноза (T × 17): текущий рынок без четверговой надбавки + удержание всплеска (+1,6 ещё 40 сессий после его конца), 0,3·mu, шум зерна, смещение −0,25."""
    rng = np.random.default_rng(100 + seed)
    hold = a - 0.4 * (DATES.dayofweek == 3)
    for s in SPIKES:
        hold[s + 40:s + 80] += 1.6
    return hold[:, None] + 0.3 * mu[None, :] - 8.0 - 0.25 + 0.15 * rng.normal(size=(T, len(mu)))


def series_frame(P: pd.DataFrame, lf: np.ndarray) -> pd.DataFrame:
    rv = P["rv"].to_numpy().reshape(T, -1)
    idx = np.arange(FIRST, T - H)
    return pd.DataFrame({"date": np.repeat(DATES[idx], rv.shape[1]), "ticker": list(load.TICKERS) * len(idx), "rv": rv[idx + H].ravel(), "f": np.exp(lf[idx]).ravel()})


def third_thursdays() -> pd.DatetimeIndex:
    d = DATES[(DATES.dayofweek == 3) & (DATES.day >= 15) & (DATES.day <= 21) & np.isin(DATES.month, [3, 6, 9, 12])]
    return pd.DatetimeIndex(d)


def write_calendar(root: Path, extra_days: tuple = ()) -> None:
    """Дни торгов = сессии панели (+ extra_days, например субботы) и квартальные экспирации с known_from = 1 января года."""
    (root / "data/calendar").mkdir(parents=True, exist_ok=True)
    days = pd.DatetimeIndex(sorted(set(DATES) | {pd.Timestamp(x) for x in extra_days}))
    pd.DataFrame({"date": days.strftime("%Y-%m-%d")}).to_csv(root / "data/calendar/torgovye_dni_moex.csv", index=False)
    e = third_thursdays()
    pd.DataFrame({"date": e.strftime("%Y-%m-%d"), "event": "q", "type": "план", "known_from": (e.year.astype(str) + "-01-01"), "known_to": ""}).to_csv(root / "data/calendar/expirations.csv", index=False)


def write_world(root: Path, seed: int = 0, corrupt_from: int | None = None, extra_row_2022: bool = False) -> Path:
    """Пишет панель, ряды F3, NOES×3, M22×3, S10av, EQ22×3 и календарь по путям, которые читает код листа. Прогнозы — от чистого мира."""
    _, a, mu = make_panel(seed)
    P = make_panel(seed, corrupt_from)[0]
    (root / "moex_volatility/data/features").mkdir(parents=True, exist_ok=True)
    (root / load.T3).mkdir(parents=True, exist_ok=True)
    P.to_parquet(root / load.PANEL, index=False)
    noes = {s: forecast(a, mu, s) for s in load.SEEDS}
    out = {"T3c3.F3.h22.s0": np.mean(list(noes.values()), axis=0), "T3c7.S10av.h22.s0": np.mean(list(noes.values()) + [forecast(a, mu, 9)], axis=0)}
    for s in load.SEEDS:
        out[f"T3c3.NOES.h22.s{s}"] = noes[s]
        out[f"T3c11.M22.h22.s{s}"] = noes[s] + 0.2
        out[f"T3c11.EQ22.h22.s{s}"] = noes[s] + 0.1 + 0.05 * np.random.default_rng(7 + s).normal(size=noes[s].shape)
    for name, lf in out.items():
        df = series_frame(P, lf)
        if extra_row_2022 and name == "T3c3.F3.h22.s0":
            df = pd.concat([df, df.iloc[[0]].assign(date=pd.Timestamp("2022-01-10"))], ignore_index=True)
        df.to_parquet(root / load.T3 / f"{name}.parquet", index=False)
    write_calendar(root)
    return root


def test_world_has_spikes_and_thursday_effect():
    P, a, _ = make_panel()
    assert a[1000:1040].mean() - a[980:1000].mean() > 1.0
    thu = DATES.dayofweek == 3
    assert a[thu].mean() - a[~thu].mean() > 0.3


def test_world_files_have_expected_shape_and_dev_window(tmp_path):
    write_world(tmp_path)
    df = pd.read_parquet(tmp_path / load.T3 / "T3c3.F3.h22.s0.parquet")
    assert len(df) == (T - H - FIRST) * 17 and df["date"].max() < pd.Timestamp("2021-12-31")
    assert (tmp_path / "data/calendar/expirations.csv").exists()


def test_world_forecast_does_not_depend_on_corruption(tmp_path):
    write_world(tmp_path / "a")
    write_world(tmp_path / "b", corrupt_from=D0)
    fa = pd.read_parquet(tmp_path / "a" / load.T3 / "T3c3.F3.h22.s0.parquet")
    fb = pd.read_parquet(tmp_path / "b" / load.T3 / "T3c3.F3.h22.s0.parquet")
    assert np.array_equal(fa["f"].to_numpy(), fb["f"].to_numpy()) and not np.allclose(fa["rv"], fb["rv"])
