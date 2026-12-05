"""K10, круг 6: мутанты на главный новый критерий каждого вида пойманы тестами «известного ответа» (подмена функции выбора → тест обязан упасть)."""
from unittest import mock

import numpy as np
import pytest

import test_kontr_ch_krug6_vybor as T
from moex_volatility.kontr.chestnyj import krug3_vybor as kv3, krug6_vybor as v6


def _sosedi_vse(sg):
    return [[j for j in range(len(sg)) if j != i] for i in range(len(sg))]               # мутант Q05: соседи — все остальные сигналы (диагонали и дальше)


def _sosedi_nikogo(sg):
    return [[] for _ in sg]                                                                # мутант Q05: сглаживания нет


def _po_otdelnosti_polnyj_maksimum(sh, sid):
    sh = np.asarray(sh, float)
    return int(np.argmax(sh if sh.ndim == 1 else sh.mean(axis=0)))                         # мутант Q03/Q04: комбинация с наибольшим Шарпом, а не из лучших по отдельности значений


def _vo_vremeni_bez_etapa_1(sh1, sh2, n1=None, n2=None):
    top = v6.luchshie(sh2, v6.N2 if n2 is None else n2)                                    # мутант Q06: только год Y−1, без отбора до Y−2
    return kv3.rezultat(top, sh2[top])


def _plato_po_maksimumu(sh, sid, n=50):
    razm = v6.setka(sid)[0]
    m = len(sh) // razm[0]
    blok = np.arange(int(np.argmax(sh)) // m * m, int(np.argmax(sh)) // m * m + m)         # мутант Q02: сигнал с лучшей одиночной комбинацией, а не с лучшим средним
    top = blok[v6.luchshie(sh[blok], n)]
    return kv3.rezultat(top, sh[top])


def _plato_na_bumagu(shs, sid, n=50):
    return [v6.plato_bumagi(sh, sid, n) for sh in shs]                                     # мутант Q01: сигнал свой у каждой бумаги, а не общий


def _postoyanstvo_obedinenie(shs, min_n=10, shag=10):
    K = len(shs[0])
    for p in range(shag, 101, shag):
        n = -(-K * p // 100)
        mask = np.zeros(K, bool)
        for s in shs:
            mask[np.argsort(-s, kind="stable")[:n]] = True                                 # мутант Q07: объединение лет вместо пересечения
        if mask.sum() >= min_n:
            return np.flatnonzero(mask), p


def _postoyanstvo_bez_rosta(shs, min_n=10, shag=10):
    K = len(shs[0])                                                                        # мутант Q07: порог не растёт (всегда первые 10 %)
    mask = np.ones(K, bool)
    for s in shs:
        verh = np.zeros(K, bool)
        verh[np.argsort(-s, kind="stable")[:-(-K * shag // 100)]] = True
        mask &= verh
    return np.flatnonzero(mask), shag


MUTANTY = [
    ("Q05: соседи — все остальные сигналы", "sosedi_signalov", _sosedi_vse, T.test_sosedi_signalov_reshetka_3x3_ugol_rebro_centr),
    ("Q05: без сглаживания", "sosedi_signalov", _sosedi_nikogo, T.test_ocenka_sosedej_sglazhivanie_menyaet_vybor_otnositelno_syrogo_maksimuma),
    ("Q03/Q04: полный максимум вместо лучших по отдельности", "luchshaya_po_otdelnosti", _po_otdelnosti_polnyj_maksimum, T.test_luchshaya_po_otdelnosti_izvestnyj_otvet_i_otlichie_ot_polnogo_maksimuma),
    ("Q06: без отбора до Y−2", "vo_vremeni", _vo_vremeni_bez_etapa_1, T.test_vo_vremeni_dva_etapa_izvestnyj_otvet),
    ("Q02: сигнал по лучшей комбинации", "plato_bumagi", _plato_po_maksimumu, T.test_plato_bumagi_i_plato_obshchij_izvestnyj_otvet),
    ("Q01: сигнал на бумагу вместо общего", "plato_obshchij", _plato_na_bumagu, T.test_plato_bumagi_i_plato_obshchij_izvestnyj_otvet),
    ("Q07: объединение вместо пересечения", "postoyanstvo", _postoyanstvo_obedinenie, T.test_postoyanstvo_porog_rastet_po_10_punktov),
    ("Q07: порог не растёт", "postoyanstvo", _postoyanstvo_bez_rosta, T.test_postoyanstvo_porog_rastet_po_10_punktov),
]


@pytest.mark.parametrize("imya,attr,zamena,test", MUTANTY, ids=[m[0] for m in MUTANTY])
def test_mutant_kriteriya_pojman(imya, attr, zamena, test):
    test()                                                                                 # честный код проходит
    with mock.patch.object(v6, attr, zamena), pytest.raises(AssertionError):
        test()
