"""Круг 21 (Z48, К24): утечка на настоящих рядах, дата 24.02.2022 (окно 2020-01-02…2023-03-31) — день общего обвала: широта хвоста на d не меньше 0,5 (Ог на h22, Лп-ш на трёх горизонтах; Ог на h5 — 0,35), слои Ог-ш и Лп-ш действуют на проверяемых строках.
Прогноз всех вариантов и составляющих на строках date ≤ d не меняется при подмене входов после d; каждый горизонт — отдельный тест (хук снимает тест дольше 60 с)."""
from __future__ import annotations

import pytest

from models_v2.gl3v.gibrid import krug21 as K

D = "2022-02-24"


@pytest.mark.parametrize("h", [1, 5, 22])
def test_utechka_2022_prognoz_na_d_ne_menyaetsya_shirina_na_d_ne_menshe_poloviny(h):
    r = K.utechka_data(D, gor=(h,))
    assert r[f"utechka_h{h}_2022"] == 0.0
    assert K.utechka_ok(r), r
    assert r[f"shirina_lp_na_d_h{h}_2022"] >= 0.5 and r[f"aktiven_lpsh_h{h}_2022"] == 1.0 and r[f"aktiven_podmena_lpsh_h{h}_2022"] == 1.0
    if h > 1:  # на h5 широта Ог 24.02.2022 — 6 из 17 (0,35), хвост h5 общий на 22.02 и 25.02; на h22 — 24.02 не меньше 0,5
        assert (r[f"shirina_og_na_d_h{h}_2022"] >= 0.5) == (h == 22) and r[f"aktiven_shirina_og_h{h}_2022"] == 1.0
        assert r[f"aktiven_ogsh_h{h}_2022"] == 1.0 and r[f"aktiven_podmena_ogsh_h{h}_2022"] == 1.0
