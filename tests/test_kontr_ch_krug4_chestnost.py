"""K10: честность каждого из 10 вариантов круга 4 на синтетическом кубе (3 бумаги, мини-сетка K = 432, без сети) и мутанты.

Порча всех цен с первой сессии года Y и порча только первой сессии Y не меняют набор комбинаций (в порядке ранга), оценки, флаг резерва — через тот же код выбора, что в счётчике.
Мутанты «окно включает последнюю сессию Y−1» и «окно включает год Y» пойманы для каждого из 10; плюс «Шарп года Y вместо Шарпа окна» и, для Y10, «экспозиция по году Y».
Размеры 100, 200, 500 близки к K = 432 или больше (набор — почти вся сетка), поэтому проверяются и масштабированные варианты (n40, n100: собственное подмножество сетки).
"""
import dataclasses
from unittest import mock

import numpy as np
import pytest

from moex_volatility.kontr.chestnyj import dvizhok, krug2_vybor as kv2, krug4_chestnost as k4c, krug4_varianty as kv, krug4_vybor as v4, krug_chestnost as kc, krug_okno as ko

VSE = list(kv.KARTA_4)
MASHTAB = [dataclasses.replace(v, kriterij=k) for v in (VSE[0], VSE[1], VSE[5], VSE[6], VSE[7], VSE[8], VSE[9]) for k in ("n40", "n100")]
Y10 = VSE[9]


@pytest.fixture(scope="module")
def stend(tmp_path_factory):
    return kc.Stend(tmp_path_factory.mktemp("stend4"), 2018)


@pytest.mark.parametrize("v", VSE + MASHTAB, ids=lambda v: f"{v.nomer}-{v.kriterij}")
def test_vybor_goda_ne_zavisit_ot_cen_goda_Y(stend, v):
    ok, msg = k4c.proverit(v, stend)
    assert ok, msg


@pytest.mark.parametrize("mutant", list(kc.mutanty()))
@pytest.mark.parametrize("v", VSE + MASHTAB, ids=lambda v: f"{v.nomer}-{v.kriterij}")
def test_mutanty_okna_pojmany_dlya_kazhdogo_varianta(stend, v, mutant):
    assert k4c.lovit_mutant(v, stend, mutant), f"{v.nomer}: мутант «{mutant}» не пойман"


@pytest.mark.parametrize("v", VSE + MASHTAB, ids=lambda v: f"{v.nomer}-{v.kriterij}")
def test_sravnenie_ne_pustoe_na_chistom_kube(stend, v):
    klyuch = kc.adapt(v, 2018).klyuch_vybora
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        razmery = [len(v4.vybor(stend.kuby["chistyj"], klyuch, sid, t, 2018, e, list(kc.TICKERY))["ks"]) for e in (0, 1, 2) for sid in ("S1", "S2") for t in kc.TICKERY]
    assert len(razmery) == 18 and min(razmery) >= 4 and len(set(razmery)) == 1, razmery      # 1 % от K = 432 — 4 комбинации (Y05); остальные — десятки и больше


def test_masshtabirovannye_nabory_sobstvennoe_podmnozhestvo_setki(stend):
    """n40 и n100 при K = 432 — набор строго меньше сетки: проверка честности не вырождается в «вся сетка при любой цене»."""
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        for v in MASHTAB:
            r = v4.vybor(stend.kuby["chistyj"], kc.adapt(v, 2018).klyuch_vybora, "S1", "X", 2018, 0, list(kc.TICKERY))
            assert len(r["ks"]) == int(v.kriterij[1:]) < kc.N_KOMB_POZ and len(set(r["ks"].tolist())) == len(r["ks"])


def test_Y10_dopusk_po_ekspozicii_chesten_pri_binding_dopuske_a_mutant_po_godu_Y_lovitsya(stend):
    """На синтетике все комбинации торгуют > 5 %, допуск 5 % ничего не отсекает. Чтобы допуск менял набор, он заменяется на «экспозиция выше медианной» (допущена половина сетки),
    размер набора — 200 (почти всё допущенное): тогда любая зависимость экспозиции от цен года Y меняет набор — мутант «экспозиция по году Y» виден."""
    v = dataclasses.replace(Y10, kriterij="n200")
    ekspoziciya = kv2.ekspoziciya_okna
    mediana = lambda ex: np.asarray(ex) > np.median(ex)

    def po_godu_Y(kub, sid, t, god, okno, e, ks=None, blok=4096):
        a0 = ko.okno_strok(kub, t, god, okno)[0]
        with mock.patch.object(ko, "okno_strok", lambda k, tt, g, o: (a0, k.granicy_goda(tt, g)[1])):
            return ekspoziciya(kub, sid, t, god, okno, e, ks, blok)

    with mock.patch.object(v4, "dopusk_ekspozicii", mediana):
        assert k4c.proverit(v, stend)[0]                                             # честный код проходит
        with mock.patch.object(dvizhok, "seti", kc.mini_seti):
            r = v4.vybor(stend.kuby["chistyj"], v.klyuch_vybora, "S1", "X", 2018, 0)
            bez_dopuska = v4.top_n(stend.kuby["chistyj"], "S1", "X", 2018, ("rash",), 0, 0, "n200")
            assert r["rezerv"] is False and r["ks"].tolist() != bez_dopuska["ks"].tolist()  # допущено ≈ 216 ≥ 200; допуск реально меняет набор (проверка не пустая)
        with mock.patch.object(kv2, "ekspoziciya_okna", po_godu_Y):
            assert not k4c.proverit(v, stend)[0], "мутант «экспозиция по году Y» не пойман"


def test_schetchik_pometit_chestnost_vseh_10_i_nechestnyj_variant_poluchit_net():
    from moex_volatility.kontr.chestnyj import krug4
    log = []
    assert krug4.proverit_chestnost(VSE, log.append) == {v.nomer: "да" for v in VSE} and len(log) == 10

    def sharpe_goda(kub, sid, t, god, okno, e, ic):
        return np.round(kub.sharpe_goda(sid, t, god, e, ic), 9)
    with mock.patch.object(ko, "sharpe_vektor", sharpe_goda):
        itog = krug4.proverit_chestnost(VSE[:2], log.append)
    assert itog == {"Y01": "нет", "Y02": "нет"}                                    # нечестный выбор: счётчик не пустит вариант в таблицу


def test_mutant_vybora_po_sharpu_goda_Y_lovitsya_dlya_vseh_vidov(stend):
    """Нечестный выбор: Шарп окна подменён Шарпом самого года Y — проверка обязана это увидеть у каждого из 10 вариантов."""
    def sharpe_goda(kub, sid, t, god, okno, e, ic):
        return np.round(kub.sharpe_goda(sid, t, god, e, ic), 9)
    for v in VSE:
        with mock.patch.object(ko, "sharpe_vektor", sharpe_goda):
            ok, _ = k4c.proverit(v, stend)
        assert not ok, f"{v.nomer}: выбор по Шарпу года Y не пойман"
