"""Р5-GRU: PIT калибровки КЛ1 GRU h22 на реальных сохранённых рядах (без сети): честный множитель ровно PIT, мутант «пул +31 д» ловится, М17 совпал с KAL_OSN."""
from __future__ import annotations

import pandas as pd
import pytest

from models_v2.gl3v.gru22 import load, pitchk, tables


@pytest.fixture(scope="module")
def gru():
    fr, _ = load.load_all()
    return fr["GRU"][0].assign(year=lambda d: d["date"].dt.year)


def test_real_gru_kl1_is_pit_exactly(gru):
    r = pitchk.pit_check(gru, "GRU")
    assert r["max_abs_diff"] == 0.0 and r["n_rows"] > 1000


def test_real_gru_mutant_future_pool_is_caught(gru):
    assert pitchk.pit_check(gru, "GRU", pitchk.LEAD)["max_abs_diff"] > 1e-3


def test_real_gru_m17_matches_kal_osn(gru):
    cal = load.apply_kl1(gru, "GRU")
    row = pd.read_csv(load.KAL_OSN).query("model == 'GRU' and h == 22").iloc[0]
    assert abs(tables.m17([gru], "full") - row["M17_full_KL0"]) < 1e-9
    assert abs(tables.m17([cal], "full") - row["M17_full"]) < 1e-9
    assert abs(tables.m17([cal], "dev") - row["M17_dev"]) < 1e-9
