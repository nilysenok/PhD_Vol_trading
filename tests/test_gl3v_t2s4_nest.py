"""T2S4: вложение — «глубина 6, три зерна» собственным движком равно записанному ряду `T2S2.K3` побитно (при `n_jobs = 4`); S1 = зерно 42 того же ряда; мутанты отличаются."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t2s4 import calc, spec as S


@pytest.fixture(scope="module")
def cx():
    return calc.make_ctx(22)


def _ref(seed: int, year: int) -> pd.DataFrame:
    d = pd.read_parquet(S.BASE_FILES[S.SEEDS.index(seed)])
    return d[d["step"] == year].sort_values(["date", "ticker"], ignore_index=True)


def _got(cx, cfg, seed, years) -> pd.DataFrame:
    return calc.series(cx, cfg, seed, years)[0].sort_values(["date", "ticker"], ignore_index=True)


@pytest.mark.parametrize("seed", S.SEEDS)
def test_base_cfg_equals_recorded_k3_bitwise_for_each_seed(cx, seed):
    for year in (2018, 2021, 2025):  # якоря 2017, 2021, 2025: охвачены окна по 2 года
        ref, got = _ref(seed, year), _got(cx, S.BASE_CFG, seed, (year,))
        assert len(got) == len(ref) and np.array_equal(got["F"].to_numpy(), ref["F"].to_numpy()) and np.array_equal(got["trees"].to_numpy(), ref["trees"].to_numpy())


def test_s1_series_is_seed_42_of_k3_bitwise(cx):
    """S1 — то же зерно 42: ряд одного зерна побитно равен зерну 42 записанного ряда K3 (выбор по потерям не участвует)."""
    got, ref = _got(cx, S.cfg_of("S1"), 42, (2021,)), _ref(42, 2021)
    assert np.array_equal(got["F"].to_numpy(), ref["F"].to_numpy())


def test_mutants_depth_and_refit_and_inputs_differ_from_base(cx):
    ref = _ref(42, 2022)  # 2022 — второй год окна якоря 2021: переобучение каждый год даёт другую модель
    for mut in (S.cfg_of("D3"), S.cfg_of("D1"), replace(S.BASE_CFG, depth=5), replace(S.BASE_CFG, refit=1), replace(S.BASE_CFG, cols="ALL")):
        assert not np.array_equal(_got(cx, mut, 42, (2022,))["F"].to_numpy(), ref["F"].to_numpy())


def test_depth_changes_leaves_and_depth_steps_respect_two_pow_depth(cx):
    """Число листьев ≤ 2^глубина на дерево: пни — ≤ 2·51, глубина 3 — ≤ 8·51 = 408 (верхняя граница карточки)."""
    for k, cap in (("D3", 408), ("D1", 102)):
        _, inf = calc.series(cx, S.cfg_of(k), 42, (2017,))
        assert 0 < inf[0]["leaves"] <= cap and inf[0]["trees"] <= 51
    assert calc.series(cx, S.BASE_CFG, 42, (2017,))[1][0]["leaves"] > 408


def test_series_carries_rv_m0_and_prediction_is_function_of_it(cx):
    df = calc.series(cx, S.cfg_of("D3"), 42, (2021,))[0]
    assert df.groupby("rv_m0")["F"].nunique().max() == 1
