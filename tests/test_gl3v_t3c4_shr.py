"""T3 цикл 4, ступень SHR (`t3c4/shr.py`): известный ответ, PIT, граница закрытых пар; мутанты — копии в scratchpad (`T3C4_MUT_DIR`), без них — skip."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t3c4 import shr as real

MUT = Path(os.environ.get("T3C4_MUT_DIR", "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/R3L4"))


def synth(n: int = 900, slope: float = 0.5, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2017-01-02", periods=n)
    rows = []
    for t in ("A", "B", "C"):
        for i, d in enumerate(dates):
            lf = rng.normal(0, 1.0)
            rows.append((d, t, float(np.exp(slope * lf + rng.normal(0, 0.3))), float(np.exp(lf)), dates[min(i + 22, n - 1)]))
    return pd.DataFrame(rows, columns=["date", "ticker", "rv", "f"] + ["tp"])


def load(name: str):
    spec = importlib.util.spec_from_file_location(name[:-3], MUT / name)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_known_slope_recovered_and_shrinks():
    o = real.shrink(synth())
    assert abs(o["b"].iloc[-1] - 0.5) < 0.06 and (o["b"] < 1).mean() > 0.5
    assert 0.9 < o["c"].iloc[-1] < 1.3


def test_pit_future_rv_does_not_change_past_forecasts():
    df = synth()
    df2 = df.assign(rv=np.where(df["date"] > "2019-06-01", df["rv"] * 5, df["rv"]))
    a, b = real.shrink(df), real.shrink(df2)
    cut = a["date"] < "2019-05-01"
    assert np.allclose(a.loc[cut, "f"], b.loc[cut, "f"])


def boundary(mod) -> tuple[bool, bool]:
    """(прогноз на d0 не меняется от RV пар с t⁺ = d0 + 1; меняется от RV пар с t⁺ = d0)."""
    df = synth(900)  # к dts[600] закрыто 578 пар на бумагу: 3 × 578 ≥ MIN_PAIRS
    dts = sorted(df["date"].unique())
    d0, d1 = dts[600], dts[601]
    base = mod.shrink(df)
    cur = (base["date"] == d0).to_numpy()
    bump = lambda m: mod.shrink(df.assign(rv=np.where(m, df["rv"] * 3, df["rv"])))  # noqa: E731
    return (bool(np.allclose(base["f"][cur], bump(df["tp"] == d1)["f"][cur])), bool(not np.allclose(base["f"][cur], bump(df["tp"] == d0)["f"][cur])))


def test_closed_pair_boundary_t_plus_equals_d_is_included_and_next_day_is_not():
    assert boundary(real) == (True, True)


def test_too_few_pairs_leaves_forecast_unchanged():
    df = synth(30)
    o = real.shrink(df)
    assert np.allclose(o["f"], df.sort_values(["date", "ticker"])["f"])


@pytest.mark.parametrize("name", ["shr_m1_closed_plus_one.py", "shr_m3_whole_sample.py"])
def test_mutants_leak_caught_by_pit(name):
    if not (MUT / name).exists():
        pytest.skip("нет копии мутанта")
    m = load(name)
    assert boundary(m) != (True, True), "мутант не пойман"


def test_mutant_no_upper_clip_caught_by_known_answer():
    if not (MUT / "shr_m2_no_upper_clip.py").exists():
        pytest.skip("нет копии мутанта")
    m = load("shr_m2_no_upper_clip.py")
    df = synth(slope=1.8)
    assert real.shrink(df)["b"].max() <= 1.0 and m.shrink(df)["b"].max() > 1.0


def test_mutant_no_level_caught_by_known_answer():
    if not (MUT / "shr_m4_no_level.py").exists():
        pytest.skip("нет копии мутанта")
    m = load("shr_m4_no_level.py")
    df = synth()
    assert abs(real.shrink(df)["c"].iloc[-1] - 1.0) > 1e-3 and (m.shrink(df)["c"] == 1.0).all()
