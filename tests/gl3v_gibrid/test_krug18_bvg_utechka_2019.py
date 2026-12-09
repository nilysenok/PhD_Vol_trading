"""Круг 18, части Б, В, Г (Z37, К21): утечка на настоящих рядах, дата 13.09.2019 (окно 2017-01-03…2019-12-31). Прогнозы Г17д и слоёв Нк, Зн, Эс на строках date ≤ d не меняются (0) при подмене rv со строк tp > d, признаков и рядов пула,
закрытий (×1,9), событий и фактов после d, цен закрытия основной сессии date > d (×1,9) и rv дня date > d (×3,7); два варианта — оценка параметров и принудительные параметры (слой действует и там, где оценка нейтральна). Горизонты — отдельными тестами (до 60 с)."""
from __future__ import annotations

import pytest

from models_v2.gl3v.gibrid import krug18_bvg as K


@pytest.mark.parametrize("h", [1, 5, 22])
def test_utechka_nastoyashchie_ryady_2019(h):
    u = K.utechka_data("2019-09-13", gor=(h,))
    assert K.utechka_ok(u), u
    assert u[f"utechka_h{h}_2019"] == 0.0 and u[f"utechka_prinud_h{h}_2019"] == 0.0
    assert u[f"aktiven_es_prinud_h{h}_2019"] == 1.0 and u[f"podmena_es_prinud_h{h}_2019"] == 1.0
