"""K1 / G3: сверка позиций с эталоном — синтетика с мутациями и одна реальная бумага (SBER). Без сети."""
import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr import dannye, sverka

COLS = ["date", "ticker", "strategy", "year", "position", "daily_gross_return"]


def sint():
    d = pd.date_range("2022-01-03", periods=6, freq="B")
    return pd.DataFrame({"date": d, "ticker": "X", "strategy": "S1", "year": 2022,
                         "position": [0.0, 1.0, 1.0, 0.0, -1.0, 0.0],
                         "daily_gross_return": [0.0, 0.01, 0.02, 0.0, -0.01, 0.0]})[COLS]


def test_odinakovye_pozicii_vse_sovpali():
    k = sverka.sverit_pozicii(sint(), sint())
    r = k.iloc[0]
    assert (r.n_kod, r.n_etalon, r.sovpalo, r.sovpalo_gross, r.pervaya_raskhozhdenie) == (6, 6, 6, 6, "")


def test_mutaciya_sdvig_pozicii_na_den_lovitsya():
    kod = sint()
    kod["position"] = kod["position"].shift(1).fillna(0.0)
    r = sverka.sverit_pozicii(kod, sint()).iloc[0]
    assert r.sovpalo < 6 and r.pervaya_raskhozhdenie == "2022-01-04"


def test_mutaciya_perepytan_znak_lovitsya():
    kod = sint()
    kod["position"] = -kod["position"]
    r = sverka.sverit_pozicii(kod, sint()).iloc[0]
    assert r.sovpalo == 3 and r.pervaya_raskhozhdenie == "2022-01-04"   # совпали только три нулевых дня


def test_propushchennyj_den_ne_schitaetsya_sovpavshim():
    kod = sint().drop(index=3)
    r = sverka.sverit_pozicii(kod, sint()).iloc[0]
    assert (r.n_kod, r.n_etalon, r.sovpalo) == (5, 6, 5) and r.pervaya_raskhozhdenie == "2022-01-06"


def test_pustoj_kod_dayot_nol_sovpadenij():
    r = sverka.sverit_pozicii(sint().iloc[0:0], sint()).iloc[0]
    assert (r.n_kod, r.sovpalo) == (0, 0) and r.pervaya_raskhozhdenie == "2022-01-03"


@pytest.fixture(scope="module")
def moex(tmp_path_factory):
    """MOEX: SBER в обоих рядах всё время вне позиции (нулевые клетки сверку не проверяют), у MOEX 112 и 133 дня в позиции."""
    from moex_volatility.kontr import pozicii_a
    pozicii_a.zagruzit_kod(tmp_path_factory.mktemp("numba"))
    ceny = dannye.zagruzit_ceny()
    return pozicii_a.pozicii_bumagi("MOEX", ceny), sverka.zagruzit_etalon()


def test_moex_pozicii_ravny_etalonu_vse_8_kletok(moex):
    kod, et = moex
    k = sverka.sverit_pozicii(kod, et[et.ticker == "MOEX"])
    assert len(k) == 8
    assert (k.sovpalo == k.n_kod).all() and (k.n_kod == k.n_etalon).all() and (k.sovpalo_gross == k.n_kod).all()
    assert (k.n_kod > 200).all()
    assert (kod[kod.strategy == "S1"].position != 0).sum() == 112 and (kod[kod.strategy == "S2"].position != 0).sum() == 133


def test_moex_mutaciya_sdvig_na_realnyh_pozicijah_lovitsya(moex):
    kod, et = moex
    m = kod.copy()
    m["position"] = m.groupby("strategy")["position"].shift(1).fillna(0.0)
    k = sverka.sverit_pozicii(m, et[et.ticker == "MOEX"])
    assert (k.sovpalo < k.n_kod).any() and (k.pervaya_raskhozhdenie != "").any()
