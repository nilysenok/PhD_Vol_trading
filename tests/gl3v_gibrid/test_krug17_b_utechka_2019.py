"""Круг 17, часть Б: утечка на настоящих рядах в окне 27.05.2019 (последняя сессия перед вступлением пересмотра MSCI 28.05.2019). Прогнозы всех вариантов и слоя Мс (и контроля) на date ≤ d не меняются (0) при подмене rv со строк tp > d, признаков, рядов пула,
закрытий, событий, фактов, не известных на d, и дат пересмотров с объявлением ≥ d (+3 суток) с фиктивным пересмотром (объявление d, вступление d + 15 суток); слои и подмена действуют (`aktiven_*` = 1)."""
from __future__ import annotations

from models_v2.gl3v.gibrid import krug17_a as A, krug17_b as B, pravila_ms as PM


def test_utechka_nastoyashchie_ryady_2019_ms_i_podmena_peresmotrov():
    u = A.utechka_data("2019-05-27", PM.zagruzit())
    assert u["utechka_2019"] == 0.0
    assert all(u[f"{k}_2019"] == 1.0 for k in ("aktiven_ds", "aktiven_dr", "aktiven_podmena", "aktiven_ms", "aktiven_podmena_ms"))
    assert B.utechka_ok(u)
