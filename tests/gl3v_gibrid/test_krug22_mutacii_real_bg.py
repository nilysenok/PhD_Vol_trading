"""Круг 22 (Z49, К25): мутации (б) и (г) на настоящих рядах (лента т2019, h5).
(б) порог широты 0 (`pravila_shir.POROG`): Ох-ш и Рс-ш равны вариантам без условия побитно (`krug22.porog_nol`), на настоящем пороге — нет; (г) H другого горизонта (`pravila_oh.stolbec_h` → `f_h1_harj`): ряд H и ряд огибающей без условия отличаются от настоящих, настоящий H — `f_harj` ленты горизонта."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.gibrid import krug16_a as G, krug21 as K21, krug22 as K, pravila_oh as OH, pravila_shir as SH


def test_mutaciya_b_porog_nol_sloi_ravny_variantam_bez_usloviya_na_nastoyashchih_ryadah():
    assert K.porog_nol(5, "T2019") == 0.0
    df, cols = G.dannye(5, "T2019")
    F = K.schitat_h(5, df, cols, K21.kontekst21())["F"]
    assert np.abs(F["G22_rssh"] - F["G22_rs"]).max() > 0 and np.abs(F["G22_ohsh"] - F["G22_oh"]).max() > 0  # при настоящем пороге слои отличаются от вариантов без условия
    assert SH.POROG == 0.5


def test_mutaciya_g_h_drugogo_gorizonta_lovitsya_na_nastoyashchih_ryadah(monkeypatch):
    df, cols = G.dannye(5, "T2019")
    ktx = K21.kontekst21()
    np.testing.assert_array_equal(OH.ln_h(df, 5), np.log(df["f_harj"].to_numpy(float)))  # H — HAR-J этого горизонта на строку
    F0 = K.schitat_h(5, df, cols, ktx)["F"]["G22_oh"]
    monkeypatch.setattr(OH, "stolbec_h", lambda h: "f_h1_harj")
    assert np.abs(OH.ln_h(df, 5) - np.log(df["f_harj"].to_numpy(float))).max() > 0
    assert np.abs(K.schitat_h(5, df, cols, ktx)["F"]["G22_oh"] / F0 - 1).max() > 0  # огибающая по H другого горизонта — другой ряд
