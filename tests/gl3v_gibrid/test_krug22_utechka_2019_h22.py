"""Круг 22 (Z49, К25): утечка на настоящих рядах, дата 10.05.2019, горизонт h22 (остальные горизонты — `test_krug22_utechka_2019.py`; хук снимает тест дольше 60 с): прогноз всех вариантов и составляющих на строках date ≤ d не меняется при подмене входов после d."""
from __future__ import annotations

from models_v2.gl3v.gibrid import krug22 as K


def test_utechka_2019_h22_prognoz_na_d_ne_menyaetsya():
    r = K.utechka_data("2019-05-10", gor=(22,))
    s = "_h22_2019"
    assert r["utechka" + s] == 0.0 and K.utechka_ok(r), r
    assert r["aktiven_nas" + s] == 1.0 and r["aktiven_shirina_rs" + s] == 1.0
    assert all(r[f"aktiven_podmena_{n}" + s] == 1.0 for n in ("ohsh", "ohn", "rssh", "rssh_g1"))
