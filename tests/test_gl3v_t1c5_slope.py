"""T1 цикл 5: сжатие наклона (c5_slope) — известный ответ на синтетике, PIT, границы наклона, сдвиг пути, мутации (копии модуля с подложенной ошибкой).
Копии мутантов пишутся в каталог из GL3V_MUT_DIR (scratchpad листа), иначе во временный."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t1c5 import c5_slope as C, c5_spec as S

TK = ("A", "B", "C")
SHIFT = 22


def synth(b: float = 0.5, n: int = 800, a_i=(0.0, 0.0, 0.0), seed: int = 1) -> pd.DataFrame:
    """z = a_i + b·x без шума: известный ответ. Цель t⁺ — через 22 сессии."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2017-01-02", periods=n + SHIFT)
    rows = []
    for t, a in zip(TK, a_i):
        x = rng.normal(-8, 0.5, n)
        rows.append(pd.DataFrame({"date": days[:n], "ticker": t, "rv": np.exp(a + b * x), "f": np.exp(x), "tp": days[SHIFT:n + SHIFT]}))
    return pd.concat(rows, ignore_index=True)


def load_mutant(tmp: Path, old: str, new: str, name: str):
    src = Path(C.__file__).read_text()
    assert old in src, "мутация не нашла строку"
    d = Path(os.environ.get("GL3V_MUT_DIR", tmp))
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.py"
    p.write_text(src.replace(old, new))
    sp = importlib.util.spec_from_file_location(f"mut_{name}", p)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def last(fr, kind):
    grid, keys, A, B, V = C.paths(fr, kind)
    return A[:, -1], B[:, -1], V[:, -1]


def test_known_slope_and_intercepts_h1_h2():
    fr = synth()
    a, b, v = last(fr, "H1")
    assert b[0] == pytest.approx(0.5, abs=1e-9) and v[0] == pytest.approx(0, abs=1e-9)
    a2, b2, v2 = last(synth(a_i=(0.0, 0.3, -0.2)), "H2")
    assert b2 == pytest.approx([0.5] * 3, abs=1e-9) and a2 == pytest.approx([0.0, 0.3, -0.2], abs=1e-9)


def test_level_control_has_unit_slope_and_mean_error():
    fr = synth()
    a, b, _ = last(fr, "L2")
    assert (b == 1).all()
    d = fr[fr["tp"] <= fr["date"].max()]
    for i, t in enumerate(TK):
        s = d[d["ticker"] == t]
        assert a[i] == pytest.approx(np.mean(np.log(s["rv"]) - np.log(s["f"])), abs=1e-9)
    assert last(fr, "L1")[1][0] == 1


def test_slope_clipped_to_declared_range():
    assert last(synth(b=-1.0), "H1")[1][0] == S.B_LO
    assert last(synth(b=3.0), "H1")[1][0] == S.B_HI


def test_identity_when_pool_small():
    fr = synth(n=200)  # закрытых пар < 2000
    for k in ("H1", "H2"):
        assert (C.apply(fr, k)["lnf"].to_numpy() == np.log(fr["f"].to_numpy())).all()


def test_apply_formula_lnf_and_F():
    fr = synth()
    out = C.apply(fr, "H1")
    r = out.iloc[-1]
    a, b, v = last(fr, "H1")
    assert r["lnf"] == pytest.approx(a[0] + b[0] * np.log(r["f"])) and r["F"] == pytest.approx(np.exp(v[0] / 2))


def test_pit_future_pairs_do_not_change_params():
    fr = synth()
    d0 = fr["date"].iloc[750]  # закрытых пар к d0 > MIN_POOL: параметры нетождественные
    base = C.paths(fr, "H2")
    alt = fr.copy()
    alt.loc[alt["tp"] > d0, "rv"] *= 7.0
    new = C.paths(alt, "H2")
    k = int(np.searchsorted(base[0], d0.to_datetime64()))
    for i in (2, 3, 4):
        assert np.array_equal(base[i][:, :k + 1], new[i][:, :k + 1])


def test_shift_reads_path_with_lag_cyclic():
    fr = synth()
    grid, keys, A, B, V = C.paths(fr, "H1")
    out = C.apply(fr, "H1", lag=300)
    r = out.iloc[-1]
    j = (len(grid) - 1 - 300) % len(grid)
    assert r["lnf"] == pytest.approx(A[0, j] + B[0, j] * np.log(r["f"]))


def test_lags_in_declared_range_distinct_and_seeded():
    lg = C.lags_of(1000, "S1")
    assert len(set(lg)) == S.K_DRAWS == len(lg) and lg.min() >= S.MARGIN and lg.max() <= 1000 - S.MARGIN
    assert (lg == C.lags_of(1000, "S1")).all() and not (lg == C.lags_of(1000, "S2")).all()


def test_mutation_closed_plus_one_caught(tmp_path):
    m = load_mutant(tmp_path, "pit._closed([sub], _x, grid)", "pit._closed([sub], _x, grid + np.timedelta64(1, 'D'))", "pit_plus1")
    fr = synth()
    d0 = fr["date"].iloc[750]
    alt = fr.copy()
    alt.loc[alt["tp"] > d0, "rv"] *= 7.0
    k = int(np.searchsorted(C.paths(fr, "H2")[0], d0.to_datetime64()))
    assert (C.paths(fr, "H2")[3][:, k] != 1).any(), "до мутации параметры должны быть нетождественными"
    # честный код не видит будущего (test_pit...), мутант видит пару с t⁺ = d + 1
    assert not np.array_equal(m.paths(fr, "H2")[3][:, :k + 1], m.paths(alt, "H2")[3][:, :k + 1])


def test_mutation_no_slope_clip_caught(tmp_path):
    m = load_mutant(tmp_path, "S.B_LO, S.B_HI", "-9.0, 9.0", "no_clip")
    assert last(synth(b=3.0), "H1")[1][0] == S.B_HI and m.paths(synth(b=3.0), "H1")[3][0, -1] == pytest.approx(3.0)


def test_mutation_level_control_with_slope_caught(tmp_path):
    m = load_mutant(tmp_path, "group, slope = S.KINDS[kind]", "group, slope = S.KINDS[kind][0], True", "l_slope")
    assert (last(synth(), "L1")[1] == 1).all() and m.paths(synth(), "L1")[3][0, -1] == pytest.approx(0.5)


def test_mutation_jensen_term_dropped_caught(tmp_path):
    m = load_mutant(tmp_path, 'out["F"] = np.exp(V[gi, di] / 2)', 'out["F"] = np.exp(V[gi, di] * 0)', "no_v")
    fr = synth()
    fr["rv"] *= np.exp(np.random.default_rng(3).normal(0, 0.5, len(fr)))  # шум: v > 0
    assert C.apply(fr, "H1")["F"].iloc[-1] > 1.0 and m.apply(fr, "H1")["F"].iloc[-1] == 1.0
