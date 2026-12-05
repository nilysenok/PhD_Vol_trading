"""K10, круг 6: честность каждого из 7 видов (Q01–Q07) на синтетическом кубе и мутанты (без сети).

Порча всех цен с первой сессии года Y и порча только первой сессии Y не меняют набор, оценки и порог; мутанты правила окна («включает последнюю сессию Y−1»,
«включает год Y») и мутант «Шарп окна = Шарп года Y» пойманы для каждого вида; сравнение не пустое; для Q06 и Q07 год Y−1 считается без последней сессии.
"""
from unittest import mock

import numpy as np
import pytest

from moex_volatility.kontr.chestnyj import dvizhok, krug6_chestnost as c6, krug6_varianty as kv, krug6_vybor as v6, krug_chestnost as kc, krug_okno as ko

VSE = list(kv.KARTA_6)


@pytest.fixture(scope="module")
def stend(tmp_path_factory):
    return kc.Stend(tmp_path_factory.mktemp("stend6"), 2018)


def test_karta_6_sem_variantov_Q01_Q07_i_nomera_popytok():
    assert [v.nomer for v in VSE] == [f"Q{i:02d}" for i in range(1, 8)] and [v.poisk for v in VSE] == list(kv.POISKI_KRUGA_6)
    assert kv.SMESHENIE + 7 * 3 == kv.N_POPYTOK == 207 and 129 + 30 + 27 == kv.SMESHENIE and not any(v.imeet_rezerv for v in VSE)
    assert len({v.klyuch_vybora for v in VSE}) == 7


@pytest.mark.parametrize("v", VSE, ids=lambda v: v.nomer)
def test_vybor_goda_ne_zavisit_ot_cen_goda_Y(stend, v):
    ok, msg = c6.chesten(v, stend)
    assert ok, msg


@pytest.mark.parametrize("mutant", list(kc.mutanty()))
@pytest.mark.parametrize("v", VSE, ids=lambda v: v.nomer)
def test_mutanty_okna_pojmany_dlya_kazhdogo_varianta(stend, v, mutant):
    assert c6.lovit_mutant(v, stend, mutant), f"{v.nomer}: мутант «{mutant}» не пойман"


@pytest.mark.parametrize("v", VSE, ids=lambda v: v.nomer)
def test_mutant_sharpe_goda_Y_pojman_dlya_kazhdogo_varianta(stend, v):
    assert c6.lovit_sharpe_goda_Y(v, stend), f"{v.nomer}: выбор по Шарпу года Y не пойман"


@pytest.mark.parametrize("v", VSE, ids=lambda v: v.nomer)
def test_sravnenie_ne_pustoe_na_chistom_kube(stend, v):
    razmery = c6.razmery_naborov(v, stend)
    assert min(razmery) >= 1 and max(razmery) >= (1 if v.poisk in ("q03", "q04") else 10), razmery


def test_Q06_etap_1_i_etap_2_oba_vliyayut_na_nabor(stend):
    """Q06 на синтетике (100 → 20): набор отличается от «просто 20 лучших по году Y−1» и от «просто 20 лучших до Y−2» — проверка, что оба этапа читаются."""
    a, b, c = c6.nastrojki()
    kub = stend.kuby["chistyj"]
    with a, b, c:
        r = v6.vybor(kub, kv.KARTA_6[5].klyuch_vybora, "S1", "X", 2018, 0)
        sh1, sh2 = v6._sharpe_do_y2(kub, "S1", "X", 2018, 0, 0), v6._sharpe_goda_y1(kub, "S1", "X", 2018, 0, 0)
    assert set(r["ks"]) != set(v6.luchshie(sh2, 20)) and set(r["ks"]) != set(v6.luchshie(sh1, 20))
    assert set(r["ks"]) <= set(v6.luchshie(sh1, 100)) and len(r["ks"]) == 20


def test_mutant_Q06_god_Y1_s_poslednej_sessiej_lovitsya_na_primitive(stend):
    """Прямо на шаге 2 Q06: Шарп года Y−1 с последней сессией зависит от первой цены Y, без неё — нет."""
    a, b, c = c6.nastrojki()
    with a, b, c:
        chist = v6._sharpe_goda_y1(stend.kuby["chistyj"], "S1", "X", 2018, 0, 0)
        for nazv in ("vse_ceny", "pervaya_sessiya"):
            assert np.array_equal(chist, v6._sharpe_goda_y1(stend.kuby[nazv], "S1", "X", 2018, 0, 0)), nazv
        with mock.patch.object(ko, "pravilo_okna", kc.mutanty()["okno_vklyuchaet_poslednyuyu_sessiyu_Y-1"]):
            assert not np.array_equal(chist, v6._sharpe_goda_y1(stend.kuby["vse_ceny"], "S1", "X", 2018, 0, 0))
            assert not np.array_equal(chist, v6._sharpe_goda_y1(stend.kuby["pervaya_sessiya"], "S1", "X", 2018, 0, 0))


def test_shag_1_Q06_i_gody_Q07_ne_zavisyat_ot_cen_Y_a_mutant_Y_zavisit(stend):
    """Шарп до конца Y−2 и годовые Шарпы Y−3, Y−2 не зависят от цен с первой сессии Y; мутант «окно включает год Y» делает шаг 1 зависимым."""
    a, b, c = c6.nastrojki()
    with a, b, c:
        chist = v6._sharpe_do_y2(stend.kuby["chistyj"], "S2", "Y", 2018, 1, 0)
        god2 = stend.kuby["chistyj"].sharpe_goda("S2", "Y", 2016, 1, 0)
        for nazv in ("vse_ceny", "pervaya_sessiya"):
            assert np.array_equal(chist, v6._sharpe_do_y2(stend.kuby[nazv], "S2", "Y", 2018, 1, 0))
            assert np.array_equal(god2, stend.kuby[nazv].sharpe_goda("S2", "Y", 2016, 1, 0))
        with mock.patch.object(ko, "pravilo_okna", kc.mutanty()["okno_vklyuchaet_god_Y"]):
            assert not np.array_equal(chist, v6._sharpe_do_y2(stend.kuby["vse_ceny"], "S2", "Y", 2018, 1, 0))


def test_nastrojki_ne_menyayut_realnuyu_setku():
    """После проверки подмены сетки и порогов сняты: реальная сетка — 27 × 108 × 24 / 9 × 108 × 24, пороги Q06 — 500 и 50."""
    assert (v6.N1, v6.N2) == (500, 50)
    assert [len(b) for b in dvizhok.seti("S1")] == [27, 108, 24] and [len(b) for b in dvizhok.seti("S2")] == [9, 108, 24]
