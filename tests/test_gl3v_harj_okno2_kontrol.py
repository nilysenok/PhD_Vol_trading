"""HARJ-OKNO2, контроль: ряды O2.W62 (окно 62 месяца, порог 100 пар) побитно равны рядам базовой K14.L6250.J5-6-8-10-12.W62.U125 из `data/regen/gl3v/HARJ/CENTR/K14/` (full и тест 2019 × h1, h5, h22; все столбцы),
sha рядов — из `CENTR/K14/STUPENI.csv`. Мутант M5: окно 62 месяца принято за 66 — контроль падает. Реальные данные (панель движка до 31.12.2025), в сеть не ходит."""
from __future__ import annotations

import dataclasses

import pytest

from models_v2.gl3v.harj_okno2 import o2_raschet as RS, o2_spec as S, o2_vyhody as V


def series(c, pf) -> dict:
    return {"full": {h: RS.forecast_full(pf, c, h) for h in S.HORIZONS}, "test": {h: RS.forecast_test(pf, c, h)[0] for h in S.HORIZONS}}


@pytest.fixture(scope="module")
def pf():
    return RS.panels()[0]


def test_w62_equals_base_bitwise_six_of_six(pf):
    res = V.kontrol_baza({S.BASE: series(S.cell_of(S.BASE), pf)})
    assert set(res) == {f"{k}.h{h}" for k in ("full", "test") for h in S.HORIZONS} and all(res.values()), res


def test_m5_62_taken_as_66_breaks_control(pf):
    bad = dataclasses.replace(S.cell_of(S.BASE), okno_mes=66)
    res = V.kontrol_baza({S.BASE: series(bad, pf)})
    assert not any(res.values()) or sum(res.values()) < 6, "мутант «62 принято за 66» не пойман контролем"
    assert not res["full.h1"], res
