"""T3, цикл 8: реальные ряды — независимый пересчёт слоя KL1, PIT слоя по усечённому ряду, вложения LM → NOES и P1raw + K1p → RG4 (с мутациями)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t3 import eng, post
from models_v2.gl3v.t3c3 import fit as f3
from models_v2.gl3v.t3c8 import fit, train


def _base(seed=42):
    return pd.read_parquet(fit.OUT / f"{fit.base_name(22, 'dev', 'seed', seed)}.parquet")


def test_l1_equals_independent_numpy_formula_on_real_series():
    out, meta = fit.apply_post("L1", 42, "dev")
    b = fit.with_tp(_base(), 22, "dev")
    c = out["f"].to_numpy() / b["f"].to_numpy()
    for i in (5, 4000, 12000, 21000):
        d = b["date"].iloc[i]
        m = b["tp"] <= d
        e = np.log(b.loc[m, "rv"] / b.loc[m, "f"])
        want = np.exp(e.var(ddof=1) / 2) if m.sum() >= 60 else 1.0
        assert np.isclose(c[i], want, rtol=1e-12), (i, c[i], want)
    assert (np.array(c[:3]) == 1.0).all() and meta["c_min"] == 1.0 and 1.0 < meta["c_mean"] < 2.0


def test_l1_pit_truncated_series_gives_same_factors_and_mutation_future_is_caught():
    b = fit.with_tp(_base(), 22, "dev")
    m = (b["date"] <= pd.Timestamp("2019-06-28")).to_numpy()
    full = fit.lay.level_layer(b)
    part = fit.lay.level_layer(b[m].reset_index(drop=True))
    assert np.array_equal(full["f"].to_numpy()[m], part["f"].to_numpy())  # ряд, усечённый по дате, даёт те же множители
    shift = lambda d: d.assign(tp=d["tp"] - pd.Timedelta(days=60))  # noqa: E731
    leak, part_leak = fit.lay.level_layer(shift(b)), fit.lay.level_layer(shift(b[m]).reset_index(drop=True))
    assert not np.array_equal(leak["f"].to_numpy()[m], part_leak["f"].to_numpy())  # мутация «пул видит будущее» меняет прошлое


def test_sm_on_real_series_keeps_keys_and_is_causal():
    out, _ = fit.apply_post("SM", 42, "dev")
    b = _base()
    assert (out["date"].to_numpy() == b["date"].to_numpy()).all() and (out["rv"].to_numpy() == b["rv"].to_numpy()).all()
    m = (b["date"] <= pd.Timestamp("2019-06-28")).to_numpy()
    part = fit.lay.smooth_lnf(b[m].reset_index(drop=True))
    assert np.array_equal(out["f"].to_numpy()[m], part["f"].to_numpy())


@pytest.mark.slow
def test_lm_base_columns_reproduce_noes_bitwise_and_memory_columns_are_causal():
    """Вложение: сквозной путь LM без добавленных столбцов даёт ряд `T3c3.NOES` (шаг 2019, зерно 42); добавленные столбцы строки t не зависят от RV дня t и позже."""
    from models_v2.gl3v.t3 import c2core
    spec = train.spec22()
    pr, X, y, _, _, _ = c2core.matrix2(22, spec["feat"], "ln", "dev")
    got = f3.fit_noes(pr, X, y, 2019, spec, 42)["test"].sort_values(["date", "ticker"], ignore_index=True)
    ref = _base()
    ref = ref[ref["date"].dt.year == 2019].sort_values(["date", "ticker"], ignore_index=True)
    assert np.array_equal(got["f"].to_numpy(), ref["f"].to_numpy())
    M = fit.lay.memory_features(pr)
    i = int(np.flatnonzero((pr["ticker"] == "SBER").to_numpy())[400])
    pr2 = pr.copy()
    j = pr2.index[(pr2["ticker"] == "SBER")][400]
    pr2.loc[j:, "rv"] = pr2.loc[j:, "rv"] * 100.0
    assert np.array_equal(fit.lay.memory_features(pr2)[: i + 1], M[: i + 1], equal_nan=True)


@pytest.mark.slow
def test_p1raw_with_k1p_reproduces_saved_rg4_bitwise_and_double_correction_is_different():
    """Вложение: сырой ряд P1 + K1p по ES-прогнозам = записанный `T3c2.RG4` (шаги 2018–2019, зерно 42); мутация «слой поверх K1p» — другой ряд."""
    fc, es, _ = train.forecast1("P1", 42, "dev", years=[2018, 2019])
    k = post.apply_k("K1p", fc, es)
    ref = pd.read_parquet(fit.OUT / "T3c2.RG4.h1.s42.parquet")
    ref = ref[ref["date"].dt.year == 2019].sort_values(["date", "ticker"], ignore_index=True)
    got = k[k["date"].dt.year == 2019].sort_values(["date", "ticker"], ignore_index=True)
    assert np.array_equal(got["f"].to_numpy(), ref["f"].to_numpy())
    twice = fit.lay.level_layer(fit.with_tp(k, 1, "dev"))
    assert not np.allclose(twice["f"].to_numpy(), k["f"].to_numpy())
