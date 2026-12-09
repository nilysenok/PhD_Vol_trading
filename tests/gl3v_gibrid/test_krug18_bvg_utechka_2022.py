"""Круг 18, части Б, В, Г (Z37, К21): утечка на настоящих рядах, дата 24.01.2022 (окно 2020-01-02…2022-06-30; в окне оценка β̂ и p уже действует). Как в `test_krug18_bvg_utechka_2019`: 0 на строках date ≤ d в обоих вариантах параметров,
слои действуют и подмена меняет их ряд после d (aktiven_*, podmena_* = 1)."""
from __future__ import annotations

import pytest

from models_v2.gl3v.gibrid import krug18_bvg as K


@pytest.mark.parametrize("h", [1, 5, 22])
def test_utechka_nastoyashchie_ryady_2022(h):
    u = K.utechka_data("2022-01-24", gor=(h,))
    assert K.utechka_ok(u), u
    assert u[f"utechka_h{h}_2022"] == 0.0 and u[f"utechka_prinud_h{h}_2022"] == 0.0
    assert u[f"aktiven_es_prinud_h{h}_2022"] == 1.0 and u[f"podmena_es_prinud_h{h}_2022"] == 1.0
