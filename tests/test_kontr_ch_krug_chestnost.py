"""K7: тест честности каждого вида варианта круга 1 на синтетическом кубе (3 бумаги, мини-сетка, без сети) и мутанты окна.

Порча всех цен с первой сессии года Y и порча только первой сессии Y не меняют набор комбинаций и веса — через тот же код выбора, что в счётчике
(`krug_vybor.vybor`). Мутанты «окно включает последнюю сессию Y−1» и «окно включает год Y» пойманы для каждого вида окна:
расширяющееся (V01, V06–V12, V16), 2/3/5 лет (V02–V04), фиксированное 2015–2021 (V05), общие (V13, V14).
"""
from unittest import mock

import numpy as np
import pytest

from moex_volatility.kontr.chestnyj import dvizhok, krug_chestnost as kc, krug_okno, krug_varianty as kv

PO_OTBORU = [v for v in kv.KARTA_1 if v.poisk not in ("tochka", "nichego")]
BEZ_OTBORA = [v for v in kv.KARTA_1 if v.poisk in ("tochka", "nichego")]


@pytest.fixture(scope="module")
def stend(tmp_path_factory):
    return kc.Stend(tmp_path_factory.mktemp("stend"), 2018)


@pytest.mark.parametrize("v", PO_OTBORU, ids=lambda v: v.nomer)
def test_vybor_goda_ne_zavisit_ot_cen_goda_Y(stend, v):
    ok, msg = kc.chesten(v, stend)
    assert ok, msg


@pytest.mark.parametrize("v", BEZ_OTBORA, ids=lambda v: v.nomer)
def test_varianty_bez_otbora_ne_chitayut_dannye(v):
    assert kc.bez_dannyh(v)       # выбор отрабатывает при kub=None: ни одна цена не читается


@pytest.mark.parametrize("mutant", list(kc.mutanty()))
@pytest.mark.parametrize("v", [x for x in PO_OTBORU], ids=lambda v: v.nomer)
def test_mutanty_okna_pojmany_dlya_kazhdogo_vida_okna(stend, v, mutant):
    assert kc.lovit_mutant(v, stend, mutant), f"{v.nomer}: мутант «{mutant}» не пойман"


def test_vidy_okon_pokryty_mutantami():
    vidy = {v.okno if v.okno[0] != "fiks" else ("fiks",) for v in PO_OTBORU} | {("obshchie",) for v in PO_OTBORU if v.poisk == "obshchie"}
    assert vidy == {("rash",), ("n", 2), ("n", 3), ("n", 5), ("fiks",), ("obshchie",)}


def test_chestnost_vidit_porchu_pervoj_sessii_otdelno(stend):
    """Порча только первой сессии Y сама по себе меняет мутантное окно «включает последнюю сессию Y−1» (контроль силы теста порчи)."""
    v = kv.KARTA_1[0]
    with mock.patch.object(krug_okno, "pravilo_okna", kc.mutanty()["okno_vklyuchaet_poslednyuyu_sessiyu_Y-1"]):
        with mock.patch.object(dvizhok, "seti", kc.mini_seti):
            ch = kc.vybor_i_ves(stend.kuby["chistyj"], v, 2018, 0, "S1")
            odna = kc.vybor_i_ves(stend.kuby["pervaya_sessiya"], v, 2018, 0, "S1")
    assert not kc.ravny(ch, odna)


def test_fiksirovannoe_okno_daet_odin_i_tot_zhe_vybor_dlya_vseh_godov_posle_okna(stend):
    """«Один раз по окну до конца 2017»: набор для 2018 = набору, вычисленному «для года 2017» (окно от года Y не зависит)."""
    v = kc.adapt(next(x for x in kv.KARTA_1 if x.nomer == "V05"), 2018)
    assert v.okno == ("fiks", 2017)
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        kub = stend.kuby["chistyj"]
        assert kc.vybor_i_ves(kub, v, 2018, 1, "S1") == kc.vybor_i_ves(kub, v, 2017, 1, "S1")


def test_chestnost_ne_prohodit_variant_s_oknom_po_godu_Y(stend):
    """Контроль: вариант, у которого окно включает год Y (как «напечатано»), тест честности отвергает."""
    v = kv.KARTA_1[0]
    with mock.patch.object(krug_okno, "pravilo_okna", kc.mutanty()["okno_vklyuchaet_god_Y"]):
        ok, _ = kc.chesten(v, stend)
    assert not ok


def test_sinteticheskie_pozicii_prichinnye():
    """Основание теста: позиция строки d синтетики зависит только от цен ≤ d (порча с даты D меняет только строки ≥ D)."""
    d, op, cl = kc.seriya(11)
    _, _, cl2 = kc.seriya(11, "2018-01-01")
    p1, p2 = kc.pozicii(cl), kc.pozicii(cl2)
    ys = int(np.argmax(d >= np.datetime64("2018-01-01")))
    assert np.array_equal(p1[:, :ys], p2[:, :ys]) and not np.array_equal(p1[:, ys:], p2[:, ys:])
