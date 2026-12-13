"""UPR9 G1: основа (текущая простая I120) воспроизводится движком листа побитно — без новых осей прогноз равен сохранённому ряду UPR8, а не «похож на него»."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t2s5 import calc as xc
from models_v2.gl3v.upr8 import gbm
from models_v2.gl3v.upr9 import evalr as E, spec as S


@pytest.fixture(scope="module")
def ctx1():
    return xc.make_ctx(1)


@pytest.mark.parametrize("seed", S.SEEDS)
def test_base_equals_upr8_i120_series_bitwise(ctx1, seed):
    df, _ = gbm.xgb_series(ctx1, S.BASE["XG1"], seed, S.DEV_YEARS)
    ref = pd.read_parquet(S.base_series_paths("XG1", "dev")[S.SEEDS.index(seed)])
    ref = ref[ref["date"].dt.year <= 2021].reset_index(drop=True)
    assert len(df) == len(ref) and np.array_equal(df["F"].to_numpy(), ref["F"].to_numpy()), f"seed {seed}"


def test_reference_files_exist():
    assert not [p for p in E.ref_files("XG1") + E.ref_files("XG22") if not Path(p).exists()]


def test_depth_changes_forecast_and_leaf_bound(ctx1):
    """Ступень действует: D3 даёт иной прогноз, чем база, и не более 8 листьев в дереве."""
    df4, i4 = gbm.xgb_series(ctx1, S.BASE["XG1"], 42, (2018,))
    df3, i3 = gbm.xgb_series(ctx1, S.cfg_of("XG1", "D3"), 42, (2018,))
    assert not np.array_equal(df4["F"].to_numpy(), df3["F"].to_numpy())
    assert all(m["leaves"] <= 8 * m["trees"] for m in i3) and any(m["leaves"] > 8 * m["trees"] for m in i4)
