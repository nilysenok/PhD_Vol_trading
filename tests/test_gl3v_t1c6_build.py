"""T1 цикл 6: сквозной прогон `build_dev` на синтетике с реальными ключами (date, ticker, t⁺) — механика таблиц, контролей и решения без реальных потерь."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.kal import calc
from models_v2.gl3v.t1c6 import c6_calc as C, c6_tables as TB


def _synthetic(window: str) -> tuple:
    raw = calc.load_frames("t1_final", 22)[0]
    raw = raw[raw["date"] <= pd.Timestamp("2021-12-31")].reset_index(drop=True)
    rng = np.random.default_rng(5)
    dates = np.sort(raw["date"].unique())
    k = pd.Series(np.arange(len(dates)), index=pd.DatetimeIndex(dates))
    mrv = np.exp(1.0 + 0.8 * np.sin(k / 60.0))
    reg = mrv.reindex(raw["date"]).to_numpy()
    f = np.exp(rng.normal(0, 0.3, len(raw)))
    y = f * np.where(reg > np.median(reg), 1.5, 0.8) * np.exp(rng.normal(0, 0.1, len(raw)))
    return raw.assign(rv=y, f=f), mrv


def test_build_dev_runs_on_synthetic_and_regime_effect_is_found(monkeypatch):
    monkeypatch.setattr(TB, "inputs", _synthetic)
    monkeypatch.setattr(C, "lags", lambda n, k=C.N_DRAWS, seed=C.SEED: np.array([300, 500]))
    T, alts, dec = TB.build_dev()
    v = T["dev_variants.csv"].set_index("variant")
    assert set(v.index) == {"R3", "R1", "R2", "CL"} and len(T["dev_draws.csv"]) == 6
    assert (v.loc[["R3", "R1", "R2"], "M17"] < v.loc["CL", "M17"]).all()
    assert (v.loc[["R3", "R1", "R2"], "rel_pct"] > 0).all() and dec["n_dates_grid"] > 1000
    assert set(alts) == {"R3", "R1", "R2", "CL"} and (T["dev_years.csv"]["year"].between(2017, 2021)).all()
    assert len(T["dev_tick.csv"]) == 17 * 4
