"""Круг 18, часть А (Z36): утечка на настоящих рядах в окне 10.05.2019 (последняя сессия перед гэпом MOEX 13.05.2019; окно 2017-01-03…2019-12-31). Прогноз всех вариантов (Г7д, Г18д, Г18р, С18д, С18р, контроли) на строках date ≤ d не меняется (0) при подмене
rv со строк tp > d, признаков и рядов пула, закрытий, событий набора и фактов четырёх проходов, не известных на d, и размеров и дат рекомендаций и решений, публикуемых позже d; слои Дс и Др и подмена действуют (aktiven_* = 1)."""
from __future__ import annotations

from models_v2.gl3v.gibrid import krug18_a as K


def test_utechka_nastoyashchie_ryady_2019_pered_gepom_moex():
    u = K.utechka_data("2019-05-10")
    assert u["utechka_2019"] == 0.0 and all(u[f"{k}_2019"] == 1.0 for k in ("aktiven_ds", "aktiven_dr", "aktiven_podmena")), u
