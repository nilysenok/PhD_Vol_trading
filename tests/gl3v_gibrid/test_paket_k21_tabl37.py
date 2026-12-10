"""Таблица 3.7: строка однозначна по периоду, горизонту и модели."""
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import paket_tabl as PT, puti
from models_v2.gl3v.gibrid.paket_k21 import CEPOCHKI

PAKETY = puti.REPO / "docs/plany/gibrid/paket"


@pytest.mark.parametrize("imya", CEPOCHKI)
def test_gorizont_i_chisla_iz_poparno(imya):
    path = PAKETY / imya
    source = pd.read_csv(path / "POPARNO.csv")
    stored = pd.read_csv(path / "TABL_3_7.csv")
    calculated = PT.tabl_3_7(source, s_gorizontom=True)

    assert list(stored.columns[:3]) == ["period", "h", "гибрид против"]
    assert not stored.duplicated(["period", "h", "гибрид против"]).any()
    assert set(stored["h"]) == {1, 5, 22}
    pd.testing.assert_series_equal(stored["h"], source["h"])
    pd.testing.assert_frame_equal(calculated, stored)
    pd.testing.assert_series_equal(
        stored["p двуст. (обычный)"].rename("p2"), source["p2"]
    )


def test_staryj_paket_sohranyaet_shemu():
    path = PAKETY / "G19d"
    source = pd.read_csv(path / "POPARNO.csv")
    stored = pd.read_csv(path / "TABL_3_7.csv")

    assert "h" not in stored.columns
    pd.testing.assert_frame_equal(PT.tabl_3_7(source), stored)
