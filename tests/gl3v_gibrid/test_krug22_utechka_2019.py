"""Круг 22 (Z49, К25): утечка на настоящих рядах, дата 10.05.2019 (окно 2017-01-03…2019-12-31): прогноз всех вариантов (три слоя, справочные Ох и Рс) и составляющих (x, τ, широта, насыщение, процентили деревьев, γ, s²) на строках date ≤ d не меняется при подмене rv со строк tp > d, признаков, рядов пула
(в том числе HAR-J, XGBoost, LightGBM) со строк date > d, закрытий, событий и фактов; оценка γ Рс и принудительная γ = 1. Подмена меняет ряды слоёв после d (проверка способна поймать утечку); насыщение деревьев на проверяемых строках есть. Каждый горизонт — отдельный тест (хук снимает тест дольше 60 с)."""
from __future__ import annotations

import pytest

from models_v2.gl3v.gibrid import krug22 as K

D = "2019-05-10"


@pytest.mark.parametrize("h", [1, 5])  # h22 — `test_krug22_utechka_2019_h22.py`
def test_utechka_2019_prognoz_na_d_ne_menyaetsya(h):
    r = K.utechka_data(D, gor=(h,))
    s = f"_h{h}_2019"
    assert r["utechka" + s] == 0.0 and K.utechka_ok(r), r
    assert r["aktiven_nas" + s] == 1.0 and r["aktiven_shirina_rs" + s] == 1.0
    assert all(r[f"aktiven_podmena_{n}" + s] == 1.0 for n in ("ohsh", "ohn", "rssh", "rssh_g1"))
    if h == 1:  # на h1 Ох-ш и Ох-н действуют на проверяемых строках 2019 года
        assert r["aktiven_ohsh" + s] == 1.0 and r["aktiven_ohn" + s] == 1.0
