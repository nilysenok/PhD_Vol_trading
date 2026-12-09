"""Круг 17, часть В (Z32, К20): утечка на настоящих рядах, дата 13.09.2019 (окно 2017-01-03…2019-12-31), горизонты h1, h5, h22. «Прогноз на d не меняется при подмене rv со строк tp > d, признаков, рядов пула, закрытий, событий и объёма с датой > d»
для Г7д, Г16д и слоя Об; слой действует на проверяемых строках, подмена меняет прогноз после d. Мутация (в) — множитель оценён со строками tp > d (крючок `pravila_ps.data_ocenki`) — ловится на цепочке h5."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.gibrid import krug17_v as K, obem as OB, pravila_ps as PPS, krug16_a as G

D = "2019-09-13"


def test_utechka_2019_prognoz_na_d_ne_menyaetsya():
    r = K.utechka_data(D)
    assert {k: v for k, v in r.items() if k.startswith("utechka")} == {f"utechka_h{h}_2019": 0.0 for h in (1, 5, 22)}
    assert all(v == 1.0 for k, v in r.items() if k.startswith("aktiven"))  # слой и подмена не вхолостую


def test_mutaciya_v_na_nastoyashchej_cepochke_h5_lovitsya(monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(PPS, "data_ocenki", lambda Dd: pd.Series(np.asarray(Dd, "datetime64[ns]")).groupby(np.asarray(Dd, "datetime64[ns]").astype("datetime64[M]")).transform("last").to_numpy("datetime64[ns]"))
        assert K.utechka_data(D, gor=(5,))["utechka_h5_2019"] > 0


def test_bez_priznaka_sloj_ravnyaetsya_g16d_pobitovo_i_g16d_ravno_baze():
    df, cols = K.srez(5, *K.DATY_UTECHKI[D])
    ktx = G.kontekst16()
    P = OB.priznak(OB.dnevnoj_obem()).assign(vsplesk=0, vsplesk_k=0)
    r = K.schitat_h(5, df, cols, ktx, P)
    assert (r["F"]["G17v_sloj"] == r["F"]["G16d"]).all() and (r["F"]["G17v_k"] == r["F"]["G16d"]).all()
    assert (r["F"]["G16d"] == G.baza(df, cols, ktx, "b", {})["f"]).all()
