"""Круг 19, части А и Б (Z42): утечка на настоящих рядах в окне 15.11.2022 (до гэпа LKOH 20.12.2022; окно 2020-01-02…2023-03-31): прогноз на строках date ≤ d не меняется (0) при подмене входов, не известных на d (см. `test_krug19_ab_utechka_2019`);
плюс мутация (б) на настоящих рядах: если p̂ считает исходы, известные позже d, проверка обязана показать утечку (> 0)."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.gibrid import krug19_ab as K, pravila_dr as DR


def test_utechka_nastoyashchie_ryady_2022_pered_gepom_lkoh():
    u = K.utechka_data("2022-11-15")
    assert u["utechka_2022"] == 0.0 and all(u[f"aktiven_{k}_2022"] == 1.0 for k in ("ds", "dr", "podmena")), u


def test_mutaciya_b_phat_po_neizvestnym_iskhodam_lovitsya_utechkoj_na_nastoyashchih_ryadah(monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(DR, "iskhody_izvestny", lambda X, d: np.ones(np.shape(d), bool))
        assert K.utechka_data("2022-11-15")["utechka_2022"] > 0.0
