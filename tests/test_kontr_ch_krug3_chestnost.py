"""K9: честность каждого из 12 вариантов круга 3 на синтетическом кубе (3 бумаги, мини-сетка, без сети) и мутанты.

Порча всех цен с первой сессии года Y и порча только первой сессии Y не меняют набор комбинаций, оценки, веса и флаг резерва — через тот же код выбора, что в счётчике.
Мутанты «окно включает последнюю сессию Y−1» и «окно включает год Y» пойманы для каждого из 12; для X12 — ещё мутанты «число входов считается по году Y» и «экспозиция по году Y».
Сравнение не пустое: на чистом кубе наборы новых видов не пусты.
"""
from unittest import mock

import numpy as np
import pytest

from moex_volatility.kontr.chestnyj import dvizhok, krug2_vybor as kv2, krug3_chestnost as k3c, krug3_vybor as v3, krug_chestnost as kc, krug_okno as ko, krug_varianty as kv

VSE = list(kv.KARTA_3)
NOVYE = [v for v in VSE if v.poisk in v3.POISKI_KRUGA_3]
X12 = VSE[-1]
_VHODY, _EKSP = v3.vhody_okna, kv2.ekspoziciya_okna


@pytest.fixture(scope="module")
def stend(tmp_path_factory):
    return kc.Stend(tmp_path_factory.mktemp("stend3"), 2018)


def test_karta_3_dvenadcat_variantov_nomera_X01_X12():
    assert [v.nomer for v in VSE] == [f"X{i:02d}" for i in range(1, 13)] and kv.KARTY[3] is kv.KARTA_3
    assert [v.nomer for v in NOVYE] == ["X01", "X02", "X06", "X07", "X08", "X09", "X10", "X12"]
    assert [v.nomer for v in VSE if v.imeet_rezerv] == ["X12"] and 12 * 3 == 36 and 93 + 36 == 129


@pytest.mark.parametrize("v", VSE, ids=lambda v: v.nomer)
def test_vybor_goda_ne_zavisit_ot_cen_goda_Y(stend, v):
    ok, msg = k3c.proverit(v, stend)
    assert ok, msg


@pytest.mark.parametrize("mutant", list(kc.mutanty()))
@pytest.mark.parametrize("v", VSE, ids=lambda v: v.nomer)
def test_mutanty_okna_pojmany_dlya_kazhdogo_varianta(stend, v, mutant):
    assert k3c.lovit_mutant(v, stend, mutant), f"{v.nomer}: мутант «{mutant}» не пойман"


@pytest.mark.parametrize("v", NOVYE, ids=lambda v: v.nomer)
def test_sravnenie_ne_pustoe_na_chistom_kube(stend, v):
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        razmery = [len(kc._vybor(stend.kuby["chistyj"], v.klyuch_vybora, sid, t, 2018, e)["ks"]) for e in (0, 1, 2) for sid in ("S1", "S2") for t in kc.TICKERY]
    assert max(razmery) >= 1 and sum(x > 0 for x in razmery) >= 6, razmery


def vhody_po_godu(kub, sid, t, god, okno, e, ks, blok=4096):
    """Мутант X12: входы считаются по строкам до конца года Y (смотрит в будущее)."""
    a0 = ko.okno_strok(kub, t, god, okno)[0]
    with mock.patch.object(ko, "okno_strok", lambda k, tt, g, o: (a0, k.granicy_goda(tt, g)[1])):
        return _VHODY(kub, sid, t, god, okno, e, ks, blok)


def ekspoziciya_po_godu(kub, sid, t, god, okno, e, ks=None, blok=4096):
    """Мутант X12: экспозиция окна считается по строкам до конца года Y."""
    a0 = ko.okno_strok(kub, t, god, okno)[0]
    with mock.patch.object(ko, "okno_strok", lambda k, tt, g, o: (a0, k.granicy_goda(tt, g)[1])):
        return _EKSP(kub, sid, t, god, okno, e, ks, blok)


def test_mutant_X12_vhody_po_godu_Y_pojman(stend):
    with mock.patch.dict(kc._KESH, clear=True):                              # память выборов не должна скрывать подмену
        assert k3c.chesten(X12, stend)[0]                                    # честный код проходит
    with mock.patch.dict(kc._KESH, clear=True), mock.patch.object(v3, "vhody_okna", vhody_po_godu):
        ok, _ = k3c.chesten(X12, stend)
    assert not ok, "мутант «входы по году Y» не пойман"


def test_vhody_i_ekspoziciya_okna_ne_zavisyat_ot_cen_goda_Y_a_mutanty_zavisyat(stend):
    """Примитивы X12 на всех комбинациях: порча цен с Y не меняет их; версии «по году Y» — меняют (допуск «экспозиция > 5 %» на синтетике почти не влияет на набор, поэтому проверка на примитиве)."""
    ks, kuby = np.arange(kc.N_KOMB_POZ), stend.kuby
    sluchai = [(e, sid, t) for e in (0, 1, 2) for sid in ("S1", "S2") for t in kc.TICKERY]
    def vektory(kub, vh, ek, e, sid, t):
        return vh(kub, sid, t, 2018, ("rash",), e, ks), ek(kub, sid, t, 2018, ("rash",), e, ks)
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        for e, sid, t in sluchai:
            ref = vektory(kuby["chistyj"], _VHODY, _EKSP, e, sid, t)
            for nazv in ("vse_ceny", "pervaya_sessiya"):
                got = vektory(kuby[nazv], _VHODY, _EKSP, e, sid, t)
                assert np.array_equal(ref[0], got[0]) and np.array_equal(ref[1], got[1]), (nazv, e, sid, t)
        razlichayutsya = [any(not np.array_equal(a, b) for a, b in zip(vektory(kuby["chistyj"], _VHODY, _EKSP, e, sid, t), vektory(kuby["vse_ceny"], vhody_po_godu, ekspoziciya_po_godu, e, sid, t))) for e, sid, t in sluchai]
    assert all(razlichayutsya), razlichayutsya


def test_mutant_vybora_po_sharpu_goda_Y_lovitsya_dlya_vseh_novyh_vidov(stend):
    """Нечестный выбор: Шарп окна подменён Шарпом самого года Y — проверка обязана это увидеть у каждого нового вида."""
    def sharpe_goda(kub, sid, t, god, okno, e, ic):
        return np.round(kub.sharpe_goda(sid, t, god, e, ic), 9)
    for v in NOVYE:
        with mock.patch.dict(kc._KESH, clear=True), mock.patch.object(ko, "sharpe_vektor", sharpe_goda):
            ok, _ = k3c.proverit(v, stend)
        assert not ok, f"{v.nomer}: выбор по Шарпу года Y не пойман"
