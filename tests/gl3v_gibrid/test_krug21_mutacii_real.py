"""Круг 21 (Z48, К24): мутации на настоящих рядах. (а) широта считается с данными дат позже d (широта даты d берётся с даты d + 1; `pravila_shir.shirina_po_datam`): проверка утечки `krug21.utechka_data` на немутированном коде даёт 0, на мутированном — больше 0.
Даты: 13.01.2022 (h5; на следующей сессии 14.01.2022 хвост общий — при подмене данных после d он другой) и 24.02.2022 (h22; на следующую сессию 25.02.2022 хвост общий и при подмене остаётся общим — мутация там не видна, на немутированном коде 0 — основная проверка утечки).
(б) порог широты 0 (`POROG`): Ог-ш и Лп-ш равны исходным Ог и Лп побитно (`krug21.porog_nol`), на настоящем пороге — нет."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.gibrid import krug16_a as G, krug21 as K, pravila_shir as SH

OKNO_2022 = ("2020-01-02", "2023-03-31")


def vpered(chislo, vsego):
    sh = np.asarray(chislo, float) / np.maximum(np.asarray(vsego, float), 1.0)
    return np.r_[sh[1:], sh[-1:]]


def test_mutaciya_a_shirina_s_dannymi_pozzhe_d_lovitsya_na_nastoyashchih_ryadah_13_01_2022(monkeypatch):
    r = lambda: K.utechka_data("2022-01-13", gor=(5,), okno=OKNO_2022)["utechka_h5_2022"]
    assert r() == 0.0
    monkeypatch.setattr(SH, "shirina_po_datam", vpered)
    assert r() > 0


def test_mutaciya_a_24_02_2022_h22_bez_mutacii_nol(monkeypatch):
    assert K.utechka_data("2022-02-24", gor=(22,))["utechka_h22_2022"] == 0.0


def test_mutaciya_b_porog_nol_sloj_raven_ishodnomu_na_nastoyashchih_ryadah():
    assert K.porog_nol(5, "T2019") == 0.0
    df, cols = G.dannye(5, "T2019")
    F = K.schitat_h(5, df, cols, K.kontekst21())["F"]
    assert np.abs(F["G21_ogsh"] - F["G21_og"]).max() > 0 and np.abs(F["G21_lpsh"] - F["G21_lp"]).max() > 0  # при настоящем пороге слои отличаются от исходных
    assert SH.POROG == 0.5
