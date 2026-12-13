"""T3S4: вложение — база `T3S2.R2` и ряд ABL (основа GF250) собственным движком (n_jobs = 2) равны записанным рядам побитно; файл `run control` описывает модели базы; группы входов вложены."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t2s5 import lad
from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3s2 import spec as S2
from models_v2.gl3v.t3s4 import fit, spec as S


@pytest.fixture(scope="module")
def mat():
    return eng.matrix(fit.H, S2.spec_of(fit.STATE)[0]["feat"], "full")


def ref(path, years) -> np.ndarray:
    d = pd.read_parquet(path)
    return d[d["date"].dt.year.isin(years)].sort_values(["date", "ticker"], ignore_index=True)["f"].to_numpy()


def got(mat, c, seed, years) -> np.ndarray:
    return fit.forecast(c, seed, years, mat)[0].sort_values(["date", "ticker"], ignore_index=True)["f"].to_numpy()


@pytest.mark.parametrize("seed", [42, 43])
def test_base_equals_recorded_r2_bitwise(mat, seed):
    i = S.C.seeds.index(seed)
    assert np.array_equal(got(mat, S.BASE_CFG, seed, (2020, 2021)), ref(S.C.base_dev[i], (2020, 2021)))


def test_abl_equals_recorded_series_bitwise_so_gf250_decided_on_the_same_series(mat):
    c = replace(S.C.cfg_of("GF250"), seeds=(42,))
    assert np.array_equal(got(mat, c, 42, (2020, 2021)), ref(S.C.reuse["GF250"][0], (2020, 2021)))


def test_mutation_other_group_or_trees_differ_from_base_and_abl(mat):
    b = ref(S.C.base_dev[0], (2021,))
    for c in (S.C.cfg_of("F12"), S.C.cfg_of("GF150"), S.C.cfg_of("GF100")):
        assert not np.array_equal(got(mat, replace(c, seeds=(42,)), 42, (2021,)), b)
    a = got(mat, replace(S.C.cfg_of("GF250"), seeds=(42,)), 42, (2021,))
    assert not np.array_equal(got(mat, replace(S.C.cfg_of("GF150"), seeds=(42,)), 42, (2021,)), a)


def test_control_file_describes_base_models_and_complexity():
    md = json.loads(S.C.control_path().read_text())["models"]
    assert {m["seed"] for m in md} == {42, 43, 44} and {m["model_year"] for m in md} == {2017, 2019, 2021, 2023, 2025}
    cx = lad.complexity(S.C, "B")
    assert cx["features"] == 23 and cx["seeds"] == 3 and cx["leaves_model"] > cx["trees_mean"] > 0 and cx["n_models"] == 5
    rc = lad.complexity(S.C, "REC")  # действующая рекомендованная T3S3.h5.S1: одно зерно, 23 признака, ES
    assert rc["features"] == 23 and rc["seeds"] == 1 and rc["n_models"] == 5 and rc["leaves_model"] > 0


def test_base_inputs_are_all_23_own_features(mat):
    assert len(fit.sel_idx(mat[3], "ALL")) == 23 and len(fit.sel_idx(mat[3], "F12")) == 12
