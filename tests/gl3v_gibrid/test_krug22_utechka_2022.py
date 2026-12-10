"""Круг 22 (Z49, К25): утечка на настоящих рядах, дата 24.02.2022 (окно 2020-01-02…2023-03-31) — день общего обвала: широта хвоста s² на d не меньше 0,5 (Рс-ш на трёх горизонтах), насыщены оба дерева у бумаг (Ох-н); широта хвоста x на d — 0,35 / 0,47 / 0,47 (меньше 0,5).
Прогноз всех вариантов (три слоя, справочные Ох и Рс) и составляющих (x, τ, широта, насыщение, процентили деревьев, γ, s²) на строках date ≤ d не меняется при подмене rv со строк tp > d, признаков, рядов пула (в том числе HAR-J, XGBoost, LightGBM) со строк date > d, закрытий, событий и фактов; оценка γ Рс и принудительная γ = 1.
Каждый горизонт — отдельный тест (хук снимает тест дольше 60 с)."""
from __future__ import annotations

import pytest

from models_v2.gl3v.gibrid import krug22 as K

D = "2022-02-24"


@pytest.mark.parametrize("h", [1, 5, 22])
def test_utechka_2022_prognoz_na_d_ne_menyaetsya_shirina_s2_na_d_ne_menshe_poloviny(h):
    r = K.utechka_data(D, gor=(h,))
    s = f"_h{h}_2022"
    assert r["utechka" + s] == 0.0 and K.utechka_ok(r), r
    assert r["shirina_rs_na_d" + s] >= 0.5 and r["aktiven_rssh" + s] == 1.0 and r["aktiven_podmena_rssh" + s] == 1.0 and r["aktiven_rssh_g1" + s] == 1.0  # Рс-ш действует на проверяемых строках, подмена меняет его ряд после d
    assert r["shirina_oh_na_d" + s] < 0.5 and r["aktiven_nas" + s] == 1.0 and r["aktiven_nas_hvost" + s] == 1.0  # деревья насыщены, на d широта x ещё ниже порога
    assert r["aktiven_ohn" + s] == 1.0 and r["aktiven_podmena_ohn" + s] == 1.0 and r["aktiven_podmena_ohsh" + s] == 1.0
