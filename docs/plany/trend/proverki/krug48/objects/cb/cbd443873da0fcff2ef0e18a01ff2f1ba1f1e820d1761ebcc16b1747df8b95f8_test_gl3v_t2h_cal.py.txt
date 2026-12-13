"""Р3-T2H: калибровка КЛ2 на сохранённых рядах — известный ответ, PIT, отказ без t⁺, мутант (копия модуля в scratchpad/gl3v/R3T2H/)."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t2h import cal

MUT_DIR = Path(os.environ.get("T2H_MUT_DIR", "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/R3T2H"))
N = 150  # дат; h = 1: цель строки i — дата i + 1, пара i закрыта на дату d ⇔ i + 1 ≤ d_idx


def frame(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=N)
    return pd.DataFrame({"date": dates, "ticker": "AAA", "rv": np.exp(rng.normal(0, 0.5, N)), "f": np.exp(rng.normal(0, 0.2, N))})


def tp_panel(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"date": df["date"], "ticker": df["ticker"], "tp": df["date"].shift(-1).fillna(df["date"].iloc[-1] + pd.Timedelta(days=1))})


def load_mut(old: str, new: str, name: str):
    src = Path(cal.__file__).read_text()
    assert src.count(old) == 1
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    p = MUT_DIR / f"cal_mut_{name}.py"
    p.write_text(src.replace(old, new))
    spec = importlib.util.spec_from_file_location(f"cal_mut_{name}", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def patched(monkeypatch):
    df = frame()
    monkeypatch.setattr(cal, "tp_of", lambda h: tp_panel(df))
    return df


def factors(mod, df: pd.DataFrame) -> np.ndarray:
    return (mod.calibrate([df], 1, "KL2")[0]["f"] / df["f"]).to_numpy()


def test_kl2_known_answer_mean_of_ratio_over_closed_pairs(patched):
    df = patched
    k = factors(cal, df)
    r = (df["rv"] / df["f"]).to_numpy()
    for i in (59, 60, 61, 100, N - 1):  # закрыты пары j ≤ i − 1 (t⁺_j = дата j + 1 ≤ дата i); меньше 60 пар — множитель 1
        exp = r[:i].mean() if i >= 60 else 1.0
        assert abs(k[i] - exp) < 1e-12, i


def test_pit_future_rv_does_not_change_past_factor(patched, monkeypatch):
    df = patched
    k0 = factors(cal, df)
    df2 = df.copy()
    df2.loc[120:, "rv"] *= 7.0
    monkeypatch.setattr(cal, "tp_of", lambda h: tp_panel(df2))
    k1 = factors(cal, df2)
    assert np.array_equal(k0[:121], k1[:121]) and not np.array_equal(k0[121:], k1[121:])  # строка 120 закрывается на дату 121


def test_mutation_pair_closed_on_its_own_date_caught(patched, monkeypatch):
    m = load_mut("    return m\n", '    m["tp"] = m["date"]\n    return m\n', "tp_eq_date")
    df = patched
    df2 = df.copy()
    df2.loc[100, "rv"] *= 7.0
    monkeypatch.setattr(m, "tp_of", lambda h: tp_panel(df))
    assert abs(factors(m, df2)[100] - factors(m, df)[100]) > 1e-3  # мутант: прогноз дня 100 видит собственный факт
    monkeypatch.setattr(cal, "tp_of", lambda h: tp_panel(df))
    assert abs(factors(cal, df2)[100] - factors(cal, df)[100]) < 1e-15  # честный путь: факт строки 100 в её множитель не входит


def test_missing_tp_refused(monkeypatch):
    df = frame()
    monkeypatch.setattr(cal, "tp_of", lambda h: tp_panel(df).iloc[:-5])
    with pytest.raises(ValueError, match="нет t⁺"):
        cal.calibrate([df], 1, "KL2")


def test_calibrate_multiplies_forecast_and_keeps_columns(patched):
    out = cal.calibrate([patched], 1, "KL2")[0]
    assert list(out.columns) == ["date", "ticker", "rv", "f"] and (out["rv"].to_numpy() == patched["rv"].to_numpy()).all()
    assert (out["f"].iloc[:60].to_numpy() == patched["f"].iloc[:60].to_numpy()).all()
