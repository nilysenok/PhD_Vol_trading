"""Круг 11 (Z16, К14): слой Лч — Лп с полураспадом max(22, 3·h). Полураспад по горизонту, на h1 и h5 Лч тождествен Лп (побитно), на h22 равен определению «в лоб» с полураспадом 66 (независимая реализация) и отличается от полураспада 22,
контроль (сдвиг на 250 дат), константа `pravila_l.POLURASPAD` возвращается после вызова (и при ошибке), «множитель на d не меняется при подмене rv со строк tp > d»; мутация (д) полураспад 22 на h22 (тест обязан различать)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_l as PL, pravila_lch as LCH, pravila_lp as LP
from tests.gl3v_gibrid.test_krug8_l import arr, oracle, sint_l


def test_poluraspad_po_gorizontu():
    assert [LCH.poluraspad(h) for h in (1, 5, 22)] == [22, 22, 66]
    assert LCH.POLURASPAD_MIN == PL.POLURASPAD == 22  # на h1 и h5 — полураспад Лп круга 9


def test_na_h1_i_h5_lch_tozhdestven_lp_pobitno():
    d = sint_l()
    lp = LP.mnozhiteli_lp(*arr(d))
    for h in (1, 5):
        r = LCH.mnozhiteli_lch(*arr(d), h)
        for k in ("m", "m_date", "s2", "sb2"):
            np.testing.assert_array_equal(r[k], lp[k])
    assert np.abs(lp["m"] - 1).max() > 0.05  # слой не вырожден


def test_na_h22_lch_ravno_opredeleniyu_v_lob_s_poluraspadom_66():
    d = sint_l()
    r = LCH.mnozhiteli_lch(*arr(d), 22)
    np.testing.assert_allclose(r["m"], oracle(d, polur=66), rtol=1e-10)
    assert np.abs(r["m"] - oracle(d, polur=22)).max() > 1e-3  # от полураспада 22 отличается


def test_mutaciya_d_poluraspad_22_na_h22_lovitsya(monkeypatch):
    d = sint_l()
    ok = LCH.mnozhiteli_lch(*arr(d), 22)["m"]
    with monkeypatch.context() as mp:
        mp.setattr(LCH, "poluraspad", lambda h: 22)  # мутация: полураспад 22 на всех горизонтах
        mut = LCH.mnozhiteli_lch(*arr(d), 22)["m"]
    assert np.abs(mut - ok).max() > 1e-3 and np.abs(mut - oracle(d, polur=22)).max() < 1e-10  # тест различает 22 и 66
    assert np.abs(ok - oracle(d, polur=66)).max() < 1e-10


def test_konstanta_vozvrashchaetsya_posle_vyzova_i_posle_oshibki():
    d = sint_l()
    LCH.mnozhiteli_lch(*arr(d), 22)
    assert PL.POLURASPAD == 22
    a = list(arr(d))
    a[2] = a[2].copy()
    a[2][3] = 0.0  # нулевой rv — отказ внутри Лп
    with pytest.raises(ValueError):
        LCH.mnozhiteli_lch(*a, 22)
    assert PL.POLURASPAD == 22


def test_kontrol_sdvig_250_dat():
    d = sint_l()
    r, k = LCH.mnozhiteli_lch(*arr(d), 22), LCH.mnozhiteli_lch(*arr(d), 22, PL.SDVIG_KONTROL)
    assert PL.SDVIG_KONTROL == 250
    np.testing.assert_array_equal(k["m_date"], np.roll(r["m_date"], 250))
    assert np.abs(k["m"] - r["m"]).max() > 1e-3


def test_do_126_izvestnyh_dat_mnozhitel_1_i_utechka():
    d = sint_l()
    r = LCH.mnozhiteli_lch(*arr(d), 22)
    D = np.sort(d["date"].unique())
    assert (r["m"][(d["date"] < D[126]).to_numpy()] == 1.0).all()
    dt = D[250]  # подмена будущего: rv со строк tp > d ×3,7, f со строк date > d ×1,6
    x = d.copy()
    x.loc[x["tp"] > dt, "rv"] *= 3.7
    x.loc[x["date"] > dt, "f"] *= 1.6
    r2 = LCH.mnozhiteli_lch(*arr(x), 22)
    ok = (d["date"] <= dt).to_numpy()
    np.testing.assert_array_equal(r["m"][ok], r2["m"][ok])
    assert np.abs(r["m"][~ok] - r2["m"][~ok]).max() > 1e-3  # проверка не вхолостую


def test_h22_otlichaetsya_ot_h1_na_odnih_i_teh_zhe_dannyh_i_fiksirovan_dlya_h5():
    d = sint_l()
    m1, m5, m22 = (LCH.mnozhiteli_lch(*arr(d), h)["m"] for h in (1, 5, 22))
    np.testing.assert_array_equal(m1, m5)
    assert np.abs(m22 - m1).max() > 1e-3
    assert isinstance(d, pd.DataFrame)
