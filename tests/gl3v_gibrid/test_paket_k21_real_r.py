"""Пакет Z50: кандидаты Г21р и С21р на настоящих рядах, пересчёт на т2019 h22 (каждый файл — не дольше 60 с). Пересчёт цепочки из панелей и фактов против рядов круга 21 до 1e-9; «без Ог-ш» = Г19р и С19р круга 19;
«без Др» на h22 = Г21 и С21 без слагаемого; c слагаемого Др — из слоя ДК h5 цепочки Г21 (на h22 слой ДК пуст: c своего горизонта ≡ 1 — мутация «c своего горизонта» ловится); части слоя Др по видам рекомендаций складываются
в вклад «помеченных строк» слоя; слагаемое Др у С21р — до Лп (мутация «после Лп» ловится)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import paket_k21 as K, paket_s as PS_, paket_vklad as PVK, pravila_dr as DR
from tests.gl3v_gibrid.test_paket_k21_real import CHISLA, K19, est, ryad  # noqa: F401
from tests.gl3v_gibrid.test_paket_s import m17_nezav, otkl_ot_ryada

pytestmark = pytest.mark.skipif(not est, reason="нет рядов круга 21 или круга 19 в копии")
VIDY = ("утверждённые", "отклонённые", "перенесённые", "изменённые")


@lru_cache(maxsize=None)
def baza(c: str, per: str, h: int) -> dict:
    return PVK.zadacha_baza(("baza", c, per, h))


@pytest.mark.parametrize("c", ["G21r", "S21r"])
def test_pereschet_na_t2019_h22_ravno_ryadu_kruga_21_i_bez_og_ravno_osnove_kruga_19(c):
    b = baza(c, "T2019", 22)
    assert otkl_ot_ryada(b, ryad(c, "T2019", 22)) < 1e-9 and b["m17"]["T2019"] == pytest.approx(CHISLA[c][("T2019", 22)], abs=5e-7)
    osnova = {"G21r": "G19r", "S21r": "S19r"}[c]
    assert b["sloi"]["Ог-ш"]["T2019"] == pytest.approx(m17_nezav(ryad(osnova, "T2019", 22, K19), 2019, 2019), abs=1e-9)  # без Ог-ш — цепочка круга 19
    assert b["sloi"]["Ог-ш"]["T2019"] - b["m17"]["T2019"] == pytest.approx(m17_nezav(ryad(osnova, "T2019", 22, K19), 2019, 2019) - m17_nezav(ryad(c, "T2019", 22), 2019, 2019), abs=1e-9)
    assert (b["sloi"]["Ог-ш"]["T2019"] - b["m17"]["T2019"] > 0) == (c == "G21r")  # на т2019 h22 слой помогает Г21р (+0,00014) и вредит С21р (−0,00004)


def test_bez_dr_g21r_ravno_g21_i_chasti_dr_po_vidam_skladyvayutsya():
    b = baza("G21r", "T2019", 22)
    s, m = b["sloi"], b["m17"]["T2019"]
    assert s["Др"]["T2019"] == pytest.approx(m17_nezav(ryad("G21", "T2019", 22), 2019, 2019), abs=1e-9)  # без Др — Г21
    assert sum(m - s[f"Др: {g}"]["T2019"] for g in VIDY) == pytest.approx(m - s["Др: помеченные строки"]["T2019"], abs=1e-12)  # вклад видов = вклад помеченных строк слоя (точно)
    assert (s["Др: помеченные строки"]["T2019"] - m) + (s["Др: пересчёт оценок"]["T2019"] - m) == pytest.approx(s["Др"]["T2019"] - m, abs=1e-12)


@lru_cache(maxsize=None)
def lenta22():
    return K.dannye(22, "T2019")


def test_c_slagaemogo_dr_iz_sloya_dk_h5_cepochki_g21_a_ne_g19d_i_ne_svoego_gorizonta():
    df, cols = lenta22()
    ct = K.ctab_h5("T2019", True)
    np.testing.assert_array_equal(df["dr_c"].to_numpy(), DR.c_stroki(df["date"], ct))
    assert len(ct) > 12 and ct.nunique() > 1
    keys = df[["ticker", "date", "tp", "rv"]]
    assert otkl_ot_ryada(dict(keys=keys, f=K.cepochka(df, cols, 22, "G21r")[0]), ryad("G21r", "T2019", 22)) < 1e-9
    own = DR.c_po_mesyacam(df["date"], K.cepochka(df, cols, 22, "G21")[3]["dk_c"])  # c слоя ДК своего горизонта (h22: гэпов нет — c ≡ 1)
    assert not np.allclose(DR.c_stroki(df["date"], own), df["dr_c"].to_numpy())
    mut = df.assign(dr_c=DR.c_stroki(df["date"], own))  # мутация: c своего горизонта
    assert otkl_ot_ryada(dict(keys=keys, f=K.cepochka(mut, cols, 22, "G21r")[0]), ryad("G21r", "T2019", 22)) > 1e-6


def test_mutaciya_slagaemoe_dr_posle_lp_u_s21r_lovitsya_na_nastoyashchih_ryadah(monkeypatch):
    orig = PS_.sloi_s

    def posle(E, E0, c, s2, sost, yadro=PS_.yadro_osnova, term=None):  # мутация: слагаемое прибавляется после Лп
        f, ex = orig(E, E0, c, s2, sost, yadro)
        return (f if term is None else f + np.asarray(term, float)), ex

    monkeypatch.setattr(PS_, "sloi_s", posle)
    df, cols = lenta22()
    f = K.cepochka(df, cols, 22, "S21r")[0]
    assert otkl_ot_ryada(dict(keys=df[["ticker", "date", "tp", "rv"]], f=f), ryad("S21r", "T2019", 22)) > 1e-6
