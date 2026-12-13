"""Р8-K1: сквозной счёт dev на боевых рядах базы (только чтение): ≥ 100 строк гэпа, вложение, сверка K1v с MECH.csv, контроли хуже K1."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4k1 import calc as CA, dec, ladder as LD, reg as RG

MECH = RG.DOC / "MECH.csv"


@pytest.fixture(scope="module")
def units():
    return {h: CA.compute(h, "dev", True, False, False, lambda *_: None) for h in (1, 5, 22)}


def test_at_least_100_gap_rows_each_h(units):
    assert {h: u["n_rows"]["K1"] for h, u in units.items()} == {1: 118, 5: 118, 22: 117}
    assert all(u["executed"] for u in units.values())


def test_embedding_zero_difference(units):
    assert all(u["emb"] == 0.0 for u in units.values())
    for u in units.values():
        m = u["g2"]["K1"] == 0
        assert np.array_equal(u["ser"]["K1"][m].view(np.int64), u["key"]["lb0"].to_numpy(float)[m].view(np.int64))


@pytest.mark.parametrize("h,series,tol", [(5, "Гибрид", 1e-9), (22, "Гибрид", 1e-9)])
def test_k1v_equals_mech_csv(units, h, series, tol):
    m = pd.read_csv(MECH)
    r = m[(m["h"] == h) & (m["series"] == series) & (m["variant"] == "K1v")].iloc[0]
    assert abs(units[h]["scores"]["K1v"]["m17"] - r["m17"]) < 2e-6 and abs(units[h]["scores"]["B0"]["m17"] - r["m17_base"]) < 2e-6   # MECH печатает 6 знаков


def test_controls_are_worse_than_k1_on_real_dev(units):
    for u in units.values():
        s = u["scores"]
        assert all(s[k]["m17"] > s["K1"]["m17"] for k in LD.CTLS)


def test_r1_decision_shape(units):
    u = units[5]
    x = dec.r1(5, u["key"], dict(u["ser"], B0=u["key"]["lb0"].to_numpy(float)), u["n_rows"]["K1"])
    assert set(x["ctl"]) == set(LD.CTLS) and "pass_card" in x and x["executed"]


def test_refuses_when_rows_below_100(units):
    u = units[1]
    x = dec.r1(1, u["key"], dict(u["ser"], B0=u["key"]["lb0"].to_numpy(float)), 99)
    assert x["executed"] is False and x["pass_card"] is False and "не исполняется" in x["reason_card"]
