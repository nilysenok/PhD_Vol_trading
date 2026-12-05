"""K10: честность каждого из 9 видов выбора круга 5 (Z01–Z09) на синтетическом кубе (3 бумаги, мини-сетка, без сети) и мутанты.

Порча всех цен с первой сессии года Y и порча только первой сессии Y не меняют набор комбинаций, оценки и полный вектор ключей ранжирования — через тот же код выбора, что в счётчике.
Мутанты «окно включает последнюю сессию Y−1» и «окно включает год Y» пойманы для каждого из 9; для Z01/Z02 — ещё мутант «дневной ряд берёт строки до конца года Y»;
для Z03–Z09 — «годовые ячейки без вычитания последней строки», «Шарп года Y вместо окна» (Z04). Сравнение не пустое: наборы на чистом кубе не пусты и не совпадают у всех критериев.
"""
from unittest import mock

import numpy as np
import pytest

from moex_volatility.kontr.chestnyj import dvizhok, krug5_chestnost as c5, krug5_karta as k5, krug5_vybor as kv, krug_chestnost as kc, krug_okno as ko, tri_ispolneniya as isp

VSE = list(k5.KARTA_5)
SMENA = [v for v in VSE if v.nomer in ("Z01", "Z02")]


@pytest.fixture(scope="module")
def stend(tmp_path_factory):
    return kc.Stend(tmp_path_factory.mktemp("stend5"), 2018)


@pytest.mark.parametrize("v", VSE, ids=lambda v: v.nomer)
def test_vybor_goda_ne_zavisit_ot_cen_goda_Y(stend, v):
    ok, msg = c5.proverit(v, stend)
    assert ok, msg


@pytest.mark.parametrize("mutant", list(kc.mutanty()))
@pytest.mark.parametrize("v", VSE, ids=lambda v: v.nomer)
def test_mutanty_okna_pojmany_dlya_kazhdogo_varianta(stend, v, mutant):
    assert c5.lovit_mutant(v, stend, mutant), f"{v.nomer}: мутант «{mutant}» не пойман"


@pytest.mark.parametrize("v", VSE, ids=lambda v: v.nomer)
def test_sravnenie_ne_pustoe_na_chistom_kube(stend, v):
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        rs = [kv.vybor(stend.kuby["chistyj"], sid, t, 2018, e, v.kriterij) for e in (0, 1, 2) for sid in ("S1", "S2") for t in kc.TICKERY]
    assert all(len(r["ks"]) == 50 and len(set(r["ks"].tolist())) == 50 for r in rs), "набор — 50 различных комбинаций"
    assert all(len(r["top10"]) == 50 and r["rezerv"] is None for r in rs)


def test_nabory_raznyh_kriteriev_ne_sovpadayut_na_chistom_kube(stend):
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        nabory = {v.nomer: tuple(kv.vybor(stend.kuby["chistyj"], "S1", "X", 2018, 0, v.kriterij)["ks"].tolist()) for v in VSE}
    assert len(set(nabory.values())) >= 6, nabory


def dnevnye_po_godu(kub, sid, t, god, okno=kv.OKNO, e=0, ic=kv.IC, blok=2048):
    """Мутант Z01/Z02: дневной ряд окна берёт строки до конца года Y (смотрит в будущее)."""
    a0 = ko.okno_strok(kub, t, god, okno)[0]
    with mock.patch.object(ko, "okno_strok", lambda k, tt, g, o: (a0, k.granicy_goda(tt, g)[1])):
        return _DNEVNYE(kub, sid, t, god, okno, e, ic, blok)


_DNEVNYE = kv.dnevnye


@pytest.mark.parametrize("v", SMENA, ids=lambda v: v.nomer)
def test_mutant_dnevnogo_ryada_do_konca_goda_Y_pojman(stend, v):
    assert c5.proverit(v, stend)[0]
    with mock.patch.object(kv, "dnevnye", dnevnye_po_godu):
        ok, _ = c5.proverit(v, stend)
    assert not ok, f"{v.nomer}: мутант «дневной ряд до конца года Y» не пойман"


def test_mutant_Sharpa_goda_Y_vmesto_okna_pojman_dlya_Z04(stend):
    """Нечестный выбор: Шарп окна подменён Шарпом самого года Y (вторичный ключ Z04) — проверка обязана это увидеть."""
    v = [x for x in VSE if x.nomer == "Z04"][0]
    def sharpe_goda(kub, sid, t, god, okno, e, ic):
        return np.round(kub.sharpe_goda(sid, t, god, e, ic), 9)
    with mock.patch.object(ko, "sharpe_vektor", sharpe_goda):
        ok, _ = c5.proverit(v, stend)
    assert not ok


def test_mutant_godovyh_yacheek_s_Y_pojman_dlya_vseh_godovyh_vidov(stend):
    """Годовые ячейки берут год Y (в `godovye` подменён диапазон лет) — выбор Z03–Z09 меняется при порче цен Y."""
    def godovye_s_Y(kub, sid, t, god, okno=kv.OKNO, e=0, ic=kv.IC):
        y = np.array(kub.yach(sid, t)[:, [kub.goda.index(g) for g in range(kub.goda[0], god + 1)], e, ic, :], float)
        return list(range(kub.goda[0], god + 1)), y[:, :, 0], y[:, :, 1], y[:, :, 2]
    for v in VSE[2:]:
        with mock.patch.object(kv, "godovye", godovye_s_Y):
            ok, _ = c5.proverit(v, stend)
        assert not ok, f"{v.nomer}: выбор по ячейкам с годом Y не пойман"


def test_mutant_Z08_vesa_ot_Y_vmesto_Y_minus_1_otlichaetsya():
    """Веса лет считаются от Y−1: подмена базы на Y сдвигает все веса (вес Y−1 ≠ 1) — известный ответ ловит."""
    from moex_volatility.kontr.chestnyj import krug5_kriterii as kr
    assert kr.vesa_let([2021], 2022)[0] == 1.0 and kr.vesa_let([2021], 2023)[0] != 1.0
