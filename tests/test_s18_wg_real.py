"""W2-G, проверяющий: независимый пересчёт из parquet (без `w1_eval`/`wg_*`) против `EVAL_TABLE.csv`/`DEC.csv`, клетка 11 = W1-A1, перестановки j = 0 = зарегистрированные ряды,
тождество 2 x 2 в одной базе, общая маска, невырожденность. Только чтение; мутации — подмена значения в копии в памяти."""
from __future__ import annotations

import glob
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
R, G, D = ROOT / "data/regen/harj_struct", ROOT / "data/regen/harj_struct/W2/G", ROOT / "docs/otchety/harj_struct/W2/G"
IDS = ["W2-G1", "W2-G1a", "W2-G1b", "W2-G1c", "W2-G1d", "W2-G1e", "W2-G1f"]
pytestmark = pytest.mark.skipif(not (G / "W2-G1f.parquet").exists() or not (D / "EVAL_TABLE.csv").exists(), reason="нет рядов W2/G")


def q_of(F, rv):
    z = rv / np.asarray(F, float)
    return float(np.mean(z - np.log(z) - 1))


@pytest.fixture(scope="module")
def w():
    rck, rcd = pd.read_parquet(R / "R/rck.parquet"), pd.read_parquet(R / "RD/rcd.parquet")
    return dict(rck=rck, rv=rck["rv"].to_numpy(float), S={i: pd.read_parquet(G / (i + ".parquet")) for i in IDS}, rcd=rcd)


def check_table(S, rck, rcd, tab):
    rv, q = rck["rv"].to_numpy(float), {}
    for i, d in S.items():
        assert (d["t_plus"].to_numpy() == rck["t_plus"].to_numpy()).all() and np.array_equal(d["rv"].to_numpy(float), rv), i
        q[i] = q_of(d["F"], rv)
    q["S-RCK"], q["S-RCD"] = q_of(rck["F"], rv), q_of(rcd["F"], rv)
    for i in S:
        assert abs(q[i] - tab.loc[i, "qlike"]) < 1e-12, i
        for b, c in (("S-RCK", "d_S-RCK_pct"), ("S-RCD", "d_S-RCD_pct"), ("W2-G1", "d_W1-A_pct")):
            assert abs(100 * (q[i] / q[b] - 1) - tab.loc[i, c]) < 1e-12, (i, b)
    return q


def test_recalc_equals_eval_table(w):
    tab = pd.read_csv(D / "EVAL_TABLE.csv", comment="#").set_index("series")
    check_table(w["S"], w["rck"], w["rcd"], tab)


def test_mutation_tampered_forecast_caught(w):
    tab = pd.read_csv(D / "EVAL_TABLE.csv", comment="#").set_index("series")
    S = {k: v.copy() for k, v in w["S"].items()}
    S["W2-G1d"].loc[S["W2-G1d"].index[1000], "F"] *= 1.0001
    with pytest.raises(AssertionError):
        check_table(S, w["rck"], w["rcd"], tab)


def test_cell11_is_w1a1_and_state_c11_is_dyn():
    assert hashlib.sha256((G / "W2-G1.parquet").read_bytes()).digest() == hashlib.sha256((R / "W1/A/W1-A1.parquet").read_bytes()).digest()
    g, w1 = pd.read_parquet(G / "state/wg_state.parquet"), pd.read_parquet(R / "W1/A/state/wa_state.parquet")
    assert (g["date"].to_numpy() == w1["date"].to_numpy()).all()
    for Y in range(2018, 2027):
        assert np.array_equal(g["c11_%d" % Y].to_numpy(), w1["dyn_%d" % Y].to_numpy()), Y


def decomp(q):
    b = q["S-RCK"]
    t = lambda x, y: 100 * (q[x] - q[y]) / b
    A = [100 * (q["A1a"] / b - 1), t("00", "A1a"), t("10", "00"), t("11", "10")]
    B = [A[0], A[1], t("01", "00"), t("11", "01")]
    return A, B


def test_identity_2x2_one_base_and_equals_dec(w):
    q = {k: q_of(w["S"][i]["F"], w["rv"]) for k, i in (("11", "W2-G1"), ("00", "W2-G1a"), ("10", "W2-G1b"), ("01", "W2-G1c"))}
    q["S-RCK"] = q_of(w["rck"]["F"], w["rv"])
    q["A1a"] = q_of(pd.read_parquet(R / "W1/A/W1-A1a.parquet")["F"], w["rv"])
    A, B = decomp(q)
    full = 100 * (q["11"] / q["S-RCK"] - 1)
    assert abs(sum(A) - full) < 1e-12 and abs(sum(B) - full) < 1e-12
    dec = pd.read_csv(D / "DEC.csv", comment="#")
    for kind, v in (("decomp_A", A), ("decomp_B", B)):
        assert np.abs(dec[dec["kind"] == kind]["value_pct"].to_numpy()[:4] - np.array(v)).max() < 1e-12, kind
    own = 100 * (q["A1a"] / q["S-RCK"] - 1) + 100 * (q["00"] / q["A1a"] - 1) + 100 * (q["10"] / q["00"] - 1) + 100 * (q["11"] / q["10"] - 1)
    assert abs(own - full) > 1e-4, "члены в собственных базах не дают точной суммы (контроль чувствительности к базе)"


def test_perm_j0_equals_registered_and_counts(w):
    for kind, i, n in (("c01", "W2-G1c", 200), ("c00", "W2-G1a", 200), ("r01", "W2-G1d", 50), ("r00", "W2-G1f", 50)):
        fs = sorted(glob.glob(str(G / ("perm/%s_j*.parquet" % kind))))
        assert len(fs) == n, kind
        d0 = pd.read_parquet(fs[0])
        assert np.array_equal(d0["F"].to_numpy(), w["S"][i]["F"].to_numpy()) and np.array_equal(d0["rv"].to_numpy(float), w["rv"]), kind
        assert json.loads(pq.read_metadata(fs[-1]).metadata[b"j"]) == n - 1


def test_common_mask_and_noncollapsed_states(w):
    act = np.vstack([w["S"][i]["active"].to_numpy(bool) for i in IDS])
    assert (act == act[0]).all() and act[0].sum() > 1000
    th = json.loads(pq.read_metadata(G / "state/wg_state.parquet").metadata[b"theta"])
    for Y, t in th.items():
        for k in ("r01", "r10", "r00"):
            assert t[k][1] < 0.999 - 1e-3 * 0.999 and t[k][4] < 1.0 - 1e-3, (Y, k)
