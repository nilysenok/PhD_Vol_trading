"""Круг 20, часть А (Z45, К23): мутации (а), (б), (в), (г) на настоящих рядах. (а) метка по гэпу текущего года, (в) q со строками tp > d, (г) g² текущего гэпа — ловятся проверкой утечки на h5 (подмена неизвестного на d меняет прогноз на строках date ≤ d);
(б) дата известности по своду вместо правила — меняет метки на настоящих событиях (число строк с другой меткой > 0; дата подмены в этой проверке ничего не меняет — сведение «известно раньше по своду» не из будущего, а из другой даты правила)."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.gibrid import krug16_a_utechka as U, krug17_a as A, krug20_a as K, pravila_sg as SG


def test_mutaciya_a_metka_po_gapu_tekushchego_goda_lovitsya_na_nastoyashchih_ryadah(monkeypatch):
    assert K.utechka_data("2019-05-10", gor=(5,))["utechka_h5_2019"] == 0.0
    monkeypatch.setattr(SG, "godovshchina", lambda G, cal: SG.blizhajshaya(G, cal))
    monkeypatch.setattr(SG, "proshlyj_izvesten", lambda G, ann, d: np.ones(len(d), bool))
    assert K.utechka_data("2019-05-10", gor=(5,))["utechka_h5_2019"] > 0


def test_mutaciya_v_q_so_strokami_tp_bolshe_d_lovitsya_na_nastoyashchih_ryadah(monkeypatch):
    monkeypatch.setattr(SG, "granica_q", lambda nachalo, d: np.full(len(d), np.datetime64("2200-01-01"), "datetime64[ns]"))
    assert K.utechka_data("2019-05-10", gor=(5,))["utechka_h5_2019"] > 0


def test_mutaciya_g_g2_tekushchego_a_ne_proshlogodnego_gapa_lovitsya_na_nastoyashchih_ryadah(monkeypatch):
    monkeypatch.setattr(SG, "vybrat_gap_g2", lambda Gp, Gc: Gc)
    assert K.utechka_data("2022-06-15", gor=(5,))["utechka_h5_2022"] > 0


def test_mutaciya_b_data_po_svodu_menyaet_metki_na_nastoyashchih_sobytiyah(monkeypatch):
    ktx = K.kontekst20()
    df, cols = U.srez(5, "2017-01-03", "2019-12-31")
    d = A.baza17(df, cols, ktx, "b", {})["d"]
    ev = SG.sobytiya_sg(ktx["raw"], ktx["cal"], ktx["S"])
    m0 = SG.metki(d, ev, ktx["cal"])["metka"]
    assert m0.sum() > 0
    monkeypatch.setattr(SG, "data_novogo", lambda e: e["svod_pit"].to_numpy("datetime64[ns]"))
    assert (SG.metki(d, ev, ktx["cal"])["metka"] != m0).sum() > 0
