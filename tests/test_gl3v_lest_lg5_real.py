"""Лестница LG5 на реальной панели (только 2017–2025): группы признаков вложены и равны F12 / F15; ступень A7 (GF175) движком пакета побитно равна записанному ряду UPR8 (контроль воспроизведения)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lest_lg5 import series, spec as LS
from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3s2 import spec as S2
from models_v2.gl3v.t3s3 import fit as f3
from models_v2.gl3v.t3s4 import fit as lf
from models_v2.gl3v.stat import series as sser


@pytest.fixture(scope="module")
def raw_mat():
    return eng.matrix(lf.H, S2.spec_of(f3.STATE)[0]["feat"], "full")


@pytest.fixture(scope="module")
def mat(raw_mat):
    return series.clip_panel(raw_mat)


def test_clip_removes_2026_rows_and_nothing_else(raw_mat, mat):
    pr0, pr = raw_mat[0], mat[0]
    assert pr0["date"].max() > pd.Timestamp("2025-12-31") >= pr["date"].max()  # загрузчик отдаёт 2026; после отсечения — нет
    assert len(pr) == int((pr0["date"] <= pd.Timestamp("2025-12-31")).sum()) and mat[1].shape[0] == len(pr) == len(mat[2])
    assert pr.index.tolist() == list(range(len(pr)))
    keep = (pr0["date"] <= pd.Timestamp("2025-12-31")).to_numpy()
    assert (pr0.loc[keep, "date"].to_numpy() == pr["date"].to_numpy()).all() and np.array_equal(raw_mat[2][keep], mat[2])


def test_groups_nested_sizes_and_equal_to_t3s4_groups(mat):
    cols = mat[3]
    g = {k: series.columns_of(k, cols) for k in LS.GROUP_SIZE}
    assert [len(g[k]) for k in ("G5", "G8", "G12", "F15")] == [5, 8, 12, 15]
    assert set(g["G5"]) < set(g["G8"]) < set(g["G12"]) < set(g["F15"])
    assert g["G12"] == lf.sel_idx(cols, "F12") and g["F15"] == lf.sel_idx(cols, "F15")
    assert "jump" in {cols[i] for i in g["G5"]}


def test_a7_series_equals_recorded_gf175_bitwise_seed42(mat):
    st = LS.BY_SID["A7"]
    df, meta = series.forecast(st, 42, LS.FULL_YEARS, mat)
    rec = pd.concat([sser.read_frame(LS.REC / f"UPR8.LG5.GF175_{s}_s42.parquet") for s in ("dev", "add")], ignore_index=True)
    m = df.merge(rec, on=["date", "ticker"], suffixes=("", "_r"))
    assert len(m) == len(rec) == len(df) and np.abs(m["f"] - m["f_r"]).max() <= 1e-9
    assert [x["n_trees"] for x in meta][:1] == [175] and {x["leaves"] for x in meta} == {175 * 8}
