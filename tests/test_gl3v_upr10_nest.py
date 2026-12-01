"""UPR10 G1: базы клеток воспроизводятся движком листа побитно (вложение): без новых осей прогноз равен сохранённому ряду, а не «похож на него»; три зерна; ссылки на диске."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.upr10 import evalr as E, gbm, spec as S

R = S.ROOT / "data/regen/gl3v/T3"
SAVED = {"LG1": lambda s: R / f"T3c5.RG4f.full.h1.s{s}.parquet", "LG22": lambda s: R / f"T3c3.NOES.h22.s{s}.parquet"}


@pytest.mark.parametrize("cell", ["LG1", "LG22"])
def test_base_equals_saved_series_bitwise(cell):
    fc, meta, _ = gbm.series(S.BASE[cell], 42, "dev")
    ref = pd.read_parquet(SAVED[cell](42))
    ref = ref[ref["date"].dt.year <= 2021]
    m = fc.merge(ref, on=["date", "ticker"], suffixes=("", "_r"))
    assert len(m) == len(fc) and len(m) >= len(ref) - 17  # у h1 в сохранённом ряду на день 2021-12-30 больше (t⁺ в 2022 у dev-матрицы нет)
    assert np.array_equal(m["f"].to_numpy(), m["f_r"].to_numpy()) and np.array_equal(m["rv"].to_numpy(), m["rv_r"].to_numpy())
    assert [x["year"] for x in meta] == list(S.DEV_YEARS) and all(x["n_inputs"] == 234 for x in meta)


def test_base_trees_equal_saved_meta_h22():
    import json
    d = json.loads(SAVED["LG22"](42).with_suffix(".json").read_text())
    _, meta, _ = gbm.series(S.BASE["LG22"], 42, "dev")
    assert [m["trees"] for m in meta] == [s["n_trees"] for s in d["steps"]]


def test_reference_files_exist_and_three_seeds():
    miss = [p for c in S.CELLS for p in E.ref_files(c) if not Path(p).exists()]
    assert not miss
    for c in S.CELLS:
        assert S.BASE[c].seeds == (42, 43, 44) and len(E.REFS[c]["base"][0]) == 3 and len(E.REFS[c]["base"][1]) == 3


def test_params_axes_apply_known_answer():
    spec = gbm.spec_of(22, "dev")
    b, t, l, m = (gbm.params(spec, c, 42, 2019) for c in (S.BASE["LG22"], S.cfg_of("LG22", "T600"), S.cfg_of("LG22", "L64"), S.cfg_of("LG22", "M2")))
    assert b["n_estimators"] == 1471 and t["n_estimators"] == 600 and l["num_leaves"] == 64 and b["num_leaves"] == 182
    assert m["min_child_samples"] == 2 * b["min_child_samples"] == 116
    s1 = gbm.spec_of(1, "dev")
    b1, t1, l1 = (gbm.params(s1, c, 42, 2020) for c in (S.BASE["LG1"], S.cfg_of("LG1", "T250"), S.cfg_of("LG1", "L8")))
    assert b1["n_estimators"] == 1568 and t1["n_estimators"] == 250 and b1["num_leaves"] == 72 and l1["num_leaves"] == 8
    assert gbm.params(s1, S.cfg_of("LG1", "L8"), 42, 2021)["num_leaves"] == 4  # потолок, а не замена: у шага с 4 листьями остаётся 4


def test_every_candidate_changes_something_and_ids_unique():
    from models_v2.gl3v.upr10 import lad
    ids = [S.rid(c, k) for c in S.CELLS for k in lad.ids_of(c)]
    assert len(ids) == len(set(ids)) == 16
    for c, ks in S.CAND.items():
        assert 4 <= len(ks) <= 6
        for k in ks:
            assert lad.merged(c, [k]) != S.BASE[c], (c, k)
