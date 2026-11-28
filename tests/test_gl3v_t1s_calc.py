"""T1S: воспроизведение текущей простой версии (K6x0 + КЛ1) кодом листа на dev, регрессоры ступеней, сложность. Реестр не трогается."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.stat import series as SS
from models_v2.gl3v.t1s import s_calc as C, s_spec as S


def synth(n: int = 2200, seed: int = 1, tickers=("A", "B", "C")) -> pd.DataFrame:
    """Синтетическая панель: ln RV — AR(1) со своим уровнем бумаги; только столбцы ticker, date, rv + цели."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", periods=n)
    parts = []
    for k, t in enumerate(tickers):
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = 0.8 * x[i - 1] + 0.3 * rng.standard_normal()
        parts.append(pd.DataFrame({"date": dates, "ticker": t, "rv": np.exp(x - 6 + 0.2 * k)}))
    p = pd.concat(parts).sort_values(["ticker", "date"]).reset_index(drop=True)
    return data._add_targets(p)


def test_x_of_known_answer_columns_are_ln_of_windows_ending_at_t():
    p = synth(60, tickers=("A",))
    for kind, n in (("har3", 3), ("dm", 2), ("m", 1)):
        X, ok = C.x_of(p, kind)
        assert X.shape == (60, n) and ok[21:].all() and not ok[:21].any()
    X, ok = C.x_of(p, "har3")
    rv = p["rv"].to_numpy()
    assert np.isclose(X[30, 0], np.log(rv[30])) and np.isclose(X[30, 1], np.log(rv[26:31].mean())) and np.isclose(X[30, 2], np.log(rv[9:31].mean()))
    Xm, _ = C.x_of(p, "m")
    assert np.isclose(Xm[30, 0], X[30, 2])  # окно месяца: ровно 22 строки, кончающиеся днём t


def test_n_params_counts_model_and_calibration():
    assert S.n_params("S1", "KL0") == 4 and S.n_params("S1", "KL1") == 5 and S.n_params("S1", "KL4") == 21
    assert S.n_params("S3", "KL3") == 4 and S.n_params("S4", "KL6b") == 3


def test_common_set_has_no_per_ticker_calibration():
    assert "KL4" in S.VARS["S1"] and all("KL4" not in S.VARS[c] for c in ("S2", "S3", "S4"))


def _s0_dev_series(h: int, raw_path):
    mine = C.frame(C.base_forecast(C.panel("dev"), "har3", "fe", h, "dev"))
    raw = pd.read_parquet(raw_path)
    raw["date"] = pd.to_datetime(raw["date"])
    return mine, raw


@pytest.mark.parametrize("h,path", [(1, S.ROOT / "data/regen/gl3v/U/T1U.K6x0_h1.parquet"), (5, S.ROOT / "data/regen/gl3v/T1/T1-U5-K6x0_h5.parquet")])
def test_s0_dev_series_equals_saved_fix_series(h, path):
    """G2: код листа на dev даёт сохранённый ряд K6x0 (full-скоуп) на тех же строках: f с допуском 1e-12."""
    mine, raw = _s0_dev_series(h, path)
    m = mine.merge(raw[["date", "ticker", "f"]], on=["date", "ticker"], suffixes=("", "_raw"))
    assert len(m) == len(mine) > 20000
    assert np.allclose(m["f"], m["f_raw"], rtol=1e-12, atol=0)


@pytest.mark.parametrize("h,ref", [(1, "T1U.K6x0"), (5, "T1-U5-K6x0")])
def test_s0_with_kl1_equals_fix_version_on_dev(h, ref):
    """Калиброванный КЛ1 ряд S0, пересчитанный листом, совпадает с рядом версии FIX (dev) на общих строках."""
    mine = C.calibrate(C.frame(C.base_forecast(C.panel("dev"), "har3", "fe", h, "dev")), h, "KL1")
    (fix,) = SS.version_frames(SS.find_version(h, ref, "KL1"), "dev")
    m = mine.merge(fix, on=["date", "ticker"], suffixes=("", "_fix"))
    assert len(m) > 20000 and np.allclose(m["f"], m["f_fix"], rtol=1e-9, atol=0)


def test_pooled_series_differs_from_fe_series():
    """Контроль «общие коэффициенты» действительно убирает свободные члены бумаг: ряды S1 и S0 различаются."""
    p = synth()
    a = C.base_forecast(p, "har3", "pool", 5, "dev")
    b = C.base_forecast(p, "har3", "fe", 5, "dev")
    assert len(a) == len(b) and not np.allclose(a["lnf"], b["lnf"])
