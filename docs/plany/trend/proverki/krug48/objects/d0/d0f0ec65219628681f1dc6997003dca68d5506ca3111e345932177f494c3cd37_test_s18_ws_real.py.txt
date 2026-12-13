"""W8-S, проверки сохранённых рядов `data/regen/harj_struct/W8/S/W8-S{1n,1c,2n,1ne}.parquet` (появятся после регистрации; до тех пор — skip).
Без QLIKE и без подгонки: структура, d / t⁺ / rv ≡ rck, F = F⁰ вне активных строк, свойство mean_T A = 1 по θ из ряда и состояниям пула (RV не нужна), связь с W6-Q (θ побитно, ln A отличается постоянной месяца = k_S − k_Q).
Логика проверок сама проверена на синтетическом ряде (tmp_path, seeds 66501) и подложенными правками ряда — `test_logic_*` (не skip)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import test_s18_ws_ver as V
from models_v2.s18 import wf_data as WFD

REAL = V.ROOT / "data/regen/harj_struct/W8/S"
W6 = V.ROOT / "data/regen/harj_struct/W6/Q"
IDS = dict(ws1n="W8-S1n", ws1c="W8-S1c", ws2n="W8-S2n", ws1ne="W8-S1ne")
Q = dict(ws1n="W6-Q1", ws2n="W6-Q2", ws1ne="W6-Q1e")
need = pytest.mark.skipif(not (REAL / "W8-S1n.parquet").exists(), reason="рядов W8-S ещё нет (до регистрации)")


def chk_basic(df: pd.DataFrame, v: str) -> None:
    ref = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv", "F"])
    assert len(df) == len(ref) == 2198
    assert all(df[c].to_numpy().tobytes() == ref[c].to_numpy().tobytes() for c in ("d", "t_plus", "rv")), "d, t⁺, rv ≠ rck"
    F, F0, done = df["F"].to_numpy(), ref["F"].to_numpy(), (df["active"] & ~df["masked"]).to_numpy()
    assert np.isfinite(F).all() and (F > 0).all()
    assert F[~done].tobytes() == F0[~done].tobytes(), "вне активных строк F ≠ F⁰ копией"
    assert np.abs(F[done] - F0[done] * np.exp(df["lnA"].to_numpy()[done])).max() <= 1e-12 * F0.max() and (df["lnA"].to_numpy()[~done] == 0).all()
    assert df["masked"].sum() == (22 if v == "ws1ne" else 1)
    assert df.loc[df["active"], "refit"].nunique() == 75 and str(df.loc[df["active"], "refit"].min().date()) == "2020-08-03"
    row = df[df["d"] == pd.Timestamp("2022-02-24")]
    assert len(row) == 1 and not bool(row["masked"].iloc[0]), "24.02.2022 удалена или в маске"
    if v == "ws1c":
        assert (df.loc[df["active"], "p0"] == 0).all()


def chk_level(df: pd.DataFrame, v: str) -> None:
    Ds = V.D()
    for m in V.months(Ds, V.KEY[v]):
        r = df.iloc[m["a"]]
        lnR, mT, hc = V.own_final(m, np.array([r["p%d" % i] for i in range(7)]))
        assert abs(np.mean(np.exp(hc)) - 1.0) <= 1e-12, "%s %s: mean_T A ≠ 1" % (v, r["refit"])
        assert abs(r["k"] + mT) <= 1e-9, "k ≠ −m_T"
        assert len(lnR) == 0 or np.abs(df["lnA"].to_numpy()[m["R"]] - lnR).max() <= 1e-9, "ln A ряда ≠ независимой пересборке"


def chk_w6(df: pd.DataFrame, dq: pd.DataFrame) -> None:
    a = (df["active"] & ~df["masked"]).to_numpy()
    assert all(df["p%d" % i].to_numpy().tobytes() == dq["p%d" % i].to_numpy().tobytes() for i in range(8)), "θ̂ ≠ W6 побитно"
    d = (df["lnA"] - dq["lnA"]).to_numpy()
    assert np.abs(d[a] - (df["k"] - dq["k"]).to_numpy()[a]).max() <= 1e-9, "разность ln A ≠ k_S − k_Q"
    assert max(np.ptp(d[a & (df["refit"] == r).to_numpy()]) for r in df.loc[a, "refit"].unique()) <= 1e-9, "не постоянная месяца"


def load(v: str) -> pd.DataFrame:
    return pd.read_parquet(REAL / (IDS[v] + ".parquet"))


@need
@pytest.mark.parametrize("v", list(IDS))
def test_real_basic_and_level(v):
    df = load(v)
    chk_basic(df, v)
    chk_level(df, v)


@need
@pytest.mark.parametrize("v", list(Q))
def test_real_vs_w6(v):
    chk_w6(load(v), pd.read_parquet(W6 / (Q[v] + ".parquet")))


@need
def test_real_only_expected_files():
    assert sorted(p.name for p in REAL.glob("*.parquet")) == sorted(i + ".parquet" for i in IDS.values())


@pytest.fixture(scope="module")
def synth():
    Ds = V.world("red")
    return {v: V.SW.assemble(Ds, v, V.walk(V.SW, v, "red")) for v in IDS}


@pytest.mark.parametrize("v", list(IDS))
def test_logic_honest_synthetic_series(synth, v):
    chk_basic(synth[v], v)
    chk_level(synth[v], v)


def test_logic_series_tamper_caught(synth):
    df = synth["ws1n"].copy()
    i = int(np.flatnonzero((df["active"] & ~df["masked"]).to_numpy())[300])
    d = df.copy()
    d.loc[i, "F"] *= 1.0001
    with pytest.raises(AssertionError):
        chk_basic(d, "ws1n")
    d = df.copy()
    d["k"] = d["k"] + 0.01
    with pytest.raises(AssertionError):
        chk_level(d, "ws1n")
    d = df.copy()
    d.loc[d["active"], "p3"] += 1e-3
    with pytest.raises(AssertionError):
        chk_level(d, "ws1n")
    d = df.copy()
    d.loc[d["d"] == pd.Timestamp("2022-02-24"), "masked"] = True
    with pytest.raises(AssertionError):
        chk_basic(d, "ws1n")


def test_logic_vs_w6_on_synthetic(synth):
    dq = V.QW.assemble(V.world("red"), "wq1", V.world_q("wq1", "red"))
    chk_w6(synth["ws1n"], dq)
    bad = dq.copy()
    bad["p2"] = bad["p2"] + 1e-9
    with pytest.raises(AssertionError):
        chk_w6(synth["ws1n"], bad)
