"""Круг 18, части Б, В, Г (Z37, К21): мутации утечки на настоящих рядах (окно 2022, дата 24.01.2022, h5). Проверка утечки (`krug18_bvg.utechka`) обязана ловить подложенные ошибки — правильная реализация даёт 0 (см. `test_krug18_bvg_utechka_2022`):
(а) β̂ и (д) p оценены со строками tp > d (`pravila_nk.chislo_izvestnyh`); (б) s̄ и z̄ по всей выборке; (в) в Зн доходность дня d + 1."""
from __future__ import annotations

import functools

import numpy as np
import pytest

from models_v2.gl3v.gibrid import krug18_bvg as K, pravila_nk as PN, pravila_zn as PZ

D = "2022-01-24"


@functools.lru_cache(maxsize=1)
def vhod():
    a, b = K.DATY_UTECHKI[D]
    df, cols = K.srez(5, a, b)
    return df, cols, K.kontekst18()


def utechka(varianty):
    df, cols, ktx = vhod()
    return K.utechka(df, cols, ktx, D, 5, varianty)


def test_mutaciya_a_i_d_stroki_tp_bolshe_d_v_ocenke_parametrov_lovitsya(monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(PN, "chislo_izvestnyh", lambda tp, Dd: np.full(len(Dd), len(tp)))
        u = utechka((("", None),))
    assert u["utechka"] > 0.0, u


def test_mutaciya_b_srednee_po_vsej_vyborke_lovitsya(monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(PN, "s_proshloe", lambda x, dj, T: np.full(len(x), float(np.mean(x))))
        mp.setattr(PZ, "z_proshloe", lambda x, dj, T: np.full(len(x), float(np.mean(x))))
        u = utechka((("_prinud", K.PRINUD),))
    assert u["utechka_prinud"] > 0.0, u


def test_mutaciya_v_dohodnost_dnya_d_plus_1_lovitsya(monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(PZ, "doxodnost", lambda c: np.log(c.shift(-1) / c))
        u = utechka((("_prinud", dict(Nk=0.0, Zn=K.PRINUD["Zn"], Es=0.0)),))
    assert u["utechka_prinud"] > 0.0, u


def test_pravilnaya_realizaciya_daet_nol_na_teh_zhe_vhodah():
    assert utechka((("_prinud", K.PRINUD),))["utechka_prinud"] == 0.0
