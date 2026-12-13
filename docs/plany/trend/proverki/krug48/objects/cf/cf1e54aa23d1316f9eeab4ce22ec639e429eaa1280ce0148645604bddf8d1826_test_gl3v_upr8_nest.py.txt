"""UPR8 G1: базы клеток воспроизводятся движком листа побитно (вложение): без новых осей прогноз равен сохранённому ряду, а не «похож на него»."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t2s5 import calc as xc
from models_v2.gl3v.upr8 import evalr as E, gbm, harj, spec as S

R = S.ROOT / "data/regen/gl3v"
HJ = {"HJ1": "T1/T1s5.Z.K1E1.KL0.dev.h1.parquet", "HJ5": "T1/T1S7.h5.Z.E2P6.KL0.dev.parquet", "HJ22": "T1/T1c10.J1b.KL0.dev.h22.parquet"}
BOOST = {"XG1": lambda s: R / f"T2/T2S5.D4_h1_dev_s{s}.parquet", "XG5": lambda s: R / f"T2/T2S5.K2_h5_dev_s{s}.parquet", "XG22": lambda s: R / f"U/T2S4/D3_h22_s{s}.parquet",
         "LG5": lambda s: R / f"T3/T3S4.h5.K2.h5.s{s}.parquet"}


@pytest.mark.parametrize("cell", sorted(HJ))
def test_harj_base_equals_saved_series_bitwise(cell):
    s, ref = harj.series_of(S.BASE[cell], "dev"), pd.read_parquet(R / HJ[cell])
    assert len(s) == len(ref) and (s["date"].to_numpy() == ref["date"].to_numpy()).all()
    assert np.array_equal(s["f"].to_numpy(), ref["f"].to_numpy())


@pytest.mark.parametrize("cell", ["XG22", "XG5", "LG5", "XG1"])
def test_boost_base_equals_saved_series_bitwise_three_seeds(cell):
    c, kind = S.BASE[cell], S.CELLS[cell][0]
    assert c.seeds == (42, 43, 44)
    cx = xc.make_ctx(c.h) if kind == "xgb" else None
    for seed in c.seeds:
        if kind == "xgb":
            df, _ = gbm.xgb_series(cx, c, seed, S.DEV_YEARS)
            col = "F"
        else:
            df, _, _ = gbm.lgb_series(c, seed, S.DEV_YEARS)
            col = "f"
        ref = pd.read_parquet(BOOST[cell](seed))
        ref = ref[ref["date"].dt.year <= 2021].reset_index(drop=True)
        assert len(df) == len(ref) and np.array_equal(df[col].to_numpy(), ref[col].to_numpy()), f"{cell} seed {seed}"


def test_reference_files_exist():
    miss = [p for c in S.CELLS for p in E.ref_files(c) if not Path(p).exists()]
    assert not miss
