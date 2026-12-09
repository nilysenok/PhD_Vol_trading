"""Круг 19, часть В (Z40, К22): мутация (в) — множитель оценён со строками tp > d (крючки `pravila_ps.data_ocenki` — оценка на конец месяца, `pravila_otn.izvestna` — все строки) — ловится проверкой утечки на настоящей цепочке h5, дата 13.09.2019."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.gibrid import krug19_v as K, pravila_otn as PO, pravila_ps as PPS

D = "2019-09-13"


def test_mutaciya_v_data_ocenki_na_nastoyashchej_cepochke_h5_lovitsya(monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(PPS, "data_ocenki", lambda Dd: pd.Series(np.asarray(Dd, "datetime64[ns]")).groupby(np.asarray(Dd, "datetime64[ns]").astype("datetime64[M]")).transform("last").to_numpy("datetime64[ns]"))
        assert K.utechka_data(D, gor=(5,))["utechka_h5_2019"] > 0


def test_mutaciya_v_izvestna_na_nastoyashchej_cepochke_h5_lovitsya(monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(PO, "izvestna", lambda tp, d0: np.ones(len(tp), bool))
        assert K.utechka_data(D, gor=(5,))["utechka_h5_2019"] > 0
