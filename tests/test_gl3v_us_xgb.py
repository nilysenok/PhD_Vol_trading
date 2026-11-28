"""Р4-T23S: свой шаг XGBoost вложен в записанный `T2U.Kv.r2` побитно; потолок деревьев и глубина; блок ES вне обучения (№ 99)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t2 import steps
from models_v2.gl3v.t2.spec import H0
from models_v2.gl3v.us import spec as S, xgbc


@pytest.fixture(scope="module")
def ctx():
    return xgbc.make_ctx()


def _ref(year: int) -> pd.DataFrame:
    d = pd.read_parquet(S.OUT / "T2U.Kv.r2_h5_s42.parquet")
    return d[d["step"] == year].sort_values(["date", "ticker"], ignore_index=True)


def test_own_step_equals_recorded_kv_r2_bitwise_at_cap_1000_depth_6_and_mutation_depth_5_differs(ctx):
    got = xgbc.series(ctx, "X1", 42, years=(2021,), hp_cap=(H0, steps.CAP)).sort_values(["date", "ticker"], ignore_index=True)
    ref = _ref(2021)
    assert len(got) == len(ref) and np.array_equal(got["F"].to_numpy(), ref["F"].to_numpy()) and np.array_equal(got["trees"].to_numpy(), ref["trees"].to_numpy())
    mut = xgbc.series(ctx, "X1", 42, years=(2021,), hp_cap=({**H0, "max_depth": 5}, steps.CAP)).sort_values(["date", "ticker"], ignore_index=True)
    assert not np.array_equal(mut["F"].to_numpy(), ref["F"].to_numpy())


def test_candidate_specs_and_cap_hold(ctx):
    assert [xgbc.hp_of(k)[0]["max_depth"] for k in ("X1", "X2", "X3", "X4")] == [6, 3, 2, 1]
    assert all(xgbc.hp_of(k)[1] == 50 for k in ("X1", "X2", "X3", "X4"))
    d = xgbc.series(ctx, "X1", 42, years=(2021,))
    assert d["trees"].max() <= 50 and np.isfinite(d["F"]).all() and (d["F"] > 0).all()
    assert (pd.read_parquet(S.paths("X1")[0])["trees"] <= 50).all()  # записанный ряд X1


def test_es_block_in_training_is_refused(ctx, monkeypatch):
    """Мутация (№ 99): в обучение попали пары с t⁺ ≤ 31.12.(Y−1), то есть блок ES. Шаг обязан отказать."""
    _, valid = ctx.target("abs")
    va = ctx.block(2020, valid)[1]
    monkeypatch.setattr(ctx, "block", lambda b, v: (ctx.full(b + 1, v), va))
    with pytest.raises(AssertionError):
        xgbc.step(ctx, 2021, 42, H0, 50)
    monkeypatch.undo()
    xgbc.step(ctx, 2021, 42, H0, 50)  # честный блок проходит
