"""Круг 22 (Z49, К25): утечка на настоящих рядах, дата 15.05.2025 (окно 2023-01-02…2025-12-30): прогноз всех вариантов (три слоя, справочные Ох и Рс) и составляющих (x, τ, широта, насыщение, процентили деревьев, γ, s²) на строках date ≤ d не меняется при подмене rv со строк tp > d, признаков, рядов пула
(в том числе HAR-J, XGBoost, LightGBM) со строк date > d, закрытий, событий и фактов; оценка γ Рс и принудительная γ = 1. Подмена меняет ряды слоёв после d; насыщение деревьев на проверяемых строках есть; Ох-ш действует на проверяемых строках всех горизонтов. Каждый горизонт — отдельный тест (хук снимает тест дольше 60 с)."""
from __future__ import annotations

import pytest

from models_v2.gl3v.gibrid import krug22 as K

D = "2025-05-15"


@pytest.mark.parametrize("h", [1, 5])  # h22 — `test_krug22_utechka_2025_h22.py`
def test_utechka_2025_prognoz_na_d_ne_menyaetsya(h):
    r = K.utechka_data(D, gor=(h,))
    s = f"_h{h}_2025"
    assert r["utechka" + s] == 0.0 and K.utechka_ok(r), r
    assert r["aktiven_nas" + s] == 1.0 and r["aktiven_ohsh" + s] == 1.0 and r["aktiven_shirina_oh" + s] == 1.0
    assert all(r[f"aktiven_podmena_{n}" + s] == 1.0 for n in ("ohsh", "ohn", "rssh", "rssh_g1"))
