"""T3S3: вложение — «R2 с ES и тремя зёрнами» тем же кодом равен `T3S2.R2.h5.s{42,43,44}` побитно (при `n_jobs = 4`); S1 на R2 — зерно 42; G250 и ABL отличаются; число листьев модели шага 2021."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3s2 import spec as S2
from models_v2.gl3v.t3s3 import fit, spec as S


@pytest.fixture(scope="module")
def mat():
    return eng.matrix(fit.H, S2.spec_of(fit.STATE)[0]["feat"], "full")


def _ref(seed: int, years) -> pd.DataFrame:
    d = pd.read_parquet(S.BASE_FILES["dev"][S.SEEDS.index(seed)])
    return d[d["date"].dt.year.isin(years)].sort_values(["date", "ticker"], ignore_index=True)


def _got(mat, cfg, seed, years):
    return fit.forecast(cfg, seed, years, mat)


@pytest.mark.parametrize("seed", S.SEEDS)
def test_base_equals_recorded_r2_bitwise(mat, seed):
    fc, meta, _ = _got(mat, S.BASE_CFG, seed, (2020, 2021))
    ref = _ref(seed, (2020, 2021))
    got = fc.sort_values(["date", "ticker"], ignore_index=True)
    assert len(got) == len(ref) and np.array_equal(got["f"].to_numpy(), ref["f"].to_numpy())
    assert [m["model_year"] for m in meta][-1] == 2021 and meta[-1]["n_fit"] == 19472


def test_s1_on_r2_is_seed_42_bitwise(mat):
    got = _got(mat, replace(S.BASE_CFG, seeds=(42,)), 42, (2021,))[0].sort_values(["date", "ticker"], ignore_index=True)
    assert np.array_equal(got["f"].to_numpy(), _ref(42, (2021,))["f"].to_numpy())


def test_mutants_g250_and_abl_differ_from_base_and_from_each_other(mat):
    ref = _ref(42, (2021,))["f"].to_numpy()
    g = _got(mat, S.cfg_of("G250"), 42, (2021,))[0].sort_values(["date", "ticker"], ignore_index=True)["f"].to_numpy()
    a = _got(mat, S.cfg_of("ABL"), 42, (2021,))[0].sort_values(["date", "ticker"], ignore_index=True)["f"].to_numpy()
    assert not np.array_equal(g, ref) and not np.array_equal(a, ref) and not np.array_equal(g, a)


def test_g250_model_2021_known_numbers(mat):
    """Известный ответ карточки: у R2 модель шага 2021 (зерно 42) — 2208 листьев на 19 472 строках; у G250 — 250 деревьев на 28 006 строках (все закрытые пары до 31.12.2020)."""
    r2 = _got(mat, S.BASE_CFG, 42, (2021,))[1][0]
    g = _got(mat, S.cfg_of("G250"), 42, (2021,))[1][0]
    assert (r2["leaves"], r2["n_trees"], r2["n_fit"]) == (2208, 276, 19472) and (g["n_trees"], g["n_fit"]) == (250, 28006) and g["leaves"] <= 250 * 9
