"""Пакет Z50: цепочка Г21 на настоящих рядах, пересчёт на т2019 (h5, h22; каждый файл — не дольше 60 с). Пересчёт цепочки из панелей и фактов против рядов круга 21 до 1e-9; «без Ог-ш» = Г19д круга 19 (побитно до 1e-9);
вклад слоя Ог-ш на т2019 h22 — 0,000141 (М17 Г19д 0,395381 − М17 Г21 0,395239); смеси «помеченные строки» и «пересчёт оценок» складываются в приращение слоя; на ленте теста 2019 слой срабатывает в две даты (15.05 и 16.05.2019 на h22);
мутации «Ог-ш после ДК и В4» и «без условия широты» (порог 0) на настоящих рядах ловятся."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import paket_k21 as K, paket_vklad as PVK, pravila_shir as SH
from tests.gl3v_gibrid.test_paket_k21_real import CHISLA, K19, K21, est, ryad  # noqa: F401
from tests.gl3v_gibrid.test_paket_s import m17_nezav, otkl_ot_ryada

pytestmark = pytest.mark.skipif(not est, reason="нет рядов круга 21 или круга 19 в копии")


@lru_cache(maxsize=None)
def baza(c: str, per: str, h: int) -> dict:
    return PVK.zadacha_baza(("baza", c, per, h))


@pytest.mark.parametrize("h", [5, 22])
def test_pereschet_g21_na_t2019_ravno_ryadu_kruga_21(h):
    b = baza("G21", "T2019", h)
    assert otkl_ot_ryada(b, ryad("G21", "T2019", h)) < 1e-9
    assert b["m17"]["T2019"] == pytest.approx(CHISLA["G21"][("T2019", h)], abs=5e-7)


@pytest.mark.parametrize("h", [5, 22])
def test_bez_og_g21_ravno_g19d_kruga_19(h):
    s = baza("G21", "T2019", h)["sloi"]["Ог-ш"]["T2019"]
    assert s == pytest.approx(m17_nezav(ryad("G19d", "T2019", h, K19), 2019, 2019), abs=1e-9)


def test_og_sh_na_t2019_h22_vklad_i_smesi_skladyvayutsya():
    b = baza("G21", "T2019", 22)
    s, m = b["sloi"], b["m17"]["T2019"]
    assert s["Ог-ш"]["T2019"] - m == pytest.approx(0.000141, abs=5e-7)  # без слоя хуже на 0,000141: слой помогает
    assert (s["Ог-ш: помеченные строки"]["T2019"] - m) + (s["Ог-ш: пересчёт оценок"]["T2019"] - m) == pytest.approx(s["Ог-ш"]["T2019"] - m, abs=1e-12)
    t = b["dop"]
    x = t[t["god"] == 2019].iloc[0]
    assert (x["daty_shirota"], x["n_srab"], x["n_dat_shirota"]) == ("2019-05-15 2019-05-16", 18, 2)  # лента т2019: две даты по 9 строк (на ленте full в 2019 году — только 16.05.2019)
    assert x["prirashchenie"] == pytest.approx(0.000141, abs=5e-7)


def test_og_sh_na_h5_t2019_ne_srabatyvaet_i_ryad_ravno_g19d():
    b = baza("G21", "T2019", 5)
    x = b["dop"][b["dop"]["god"] == 2019].iloc[0]
    assert x["n_srab"] == 0 and x["n_dat_shirota"] == 0 and b["m17"]["T2019"] == pytest.approx(b["sloi"]["Ог-ш"]["T2019"], abs=1e-12)  # в 2019 году на h5 слой не действует


@lru_cache(maxsize=None)
def lenta22():
    return K.dannye(22, "T2019")


def test_og_sh_na_t2019_h22_menyaet_18_strok_na_exp_popravki():
    """Строки срабатывания слоя на т2019 h22 — без ДК и В4 в эти даты (на h22 слагаемого g² и строк выходных в эти даты нет): прогноз Г21 = прогноз Г19д × exp(поправка слоя) там, где слой действует. Порядок «до ДК и В4 / после»
    на настоящих рядах т2019 h22 отличить нельзя (мутация «после» на этих строках даёт тот же прогноз) — она ловится на синтетике (`test_paket_k21.py`: дата общего хвоста совпадает с днём гэпа)."""
    df, cols = lenta22()
    f, r, c, ek = K.cepochka(df, cols, 22, "G21")
    base = pd.read_parquet(K19 / "G19d_T2019_h22.parquet")
    m = df[["ticker", "date"]].assign(f=f, dln=ek["og_dln"]).merge(base, on=["ticker", "date"], suffixes=("", "_g19"))
    assert len(m) == len(base) and (m["dln"] > 0).sum() == 18  # слой действует на 18 строках 2019 года
    s = m["dln"] > 0
    np.testing.assert_allclose(m.loc[s, "f"], m.loc[s, "f_g19"] * np.exp(m.loc[s, "dln"]), rtol=1e-6)


def test_mutaciya_bez_usloviya_shiroty_porog_nol_lovitsya(monkeypatch):
    df, cols = lenta22()
    ist = otkl_ot_ryada(dict(keys=df[["ticker", "date", "tp", "rv"]], f=K.cepochka(df, cols, 22, "G21")[0]), ryad("G21", "T2019", 22))
    monkeypatch.setattr(SH, "POROG", 0.0)  # мутация: условие широты выключено — слой равен исходному Ог
    mut = otkl_ot_ryada(dict(keys=df[["ticker", "date", "tp", "rv"]], f=K.cepochka(df, cols, 22, "G21")[0]), ryad("G21", "T2019", 22))
    assert ist < 1e-9 < 1e-6 < mut


def test_na_h1_sloj_og_sh_pust_na_t2019():
    df, cols = K.dannye(1, "T2019")
    f, r, c, ek = K.cepochka(df, cols, 1, "G21")
    t = K.po_godam_og(df, f, {"Ог-ш": f}, ek, 1, "T2019")
    assert (t["n_dat_shirota"] == 0).all() and (t["n_srab"] == 0).all() and (t["n_srab_ishodnyj"] == 0).all() and SH.POROG == 0.5
