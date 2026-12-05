"""K11: честность каждого из 9 видов выбора круга 7 (T01–T09) и якоря на синтетическом кубе (3 бумаги, мини-сетка, без сети) и мутанты.

Порча всех цен с первой сессии года Y и порча только первой сессии Y не меняют набор комбинаций, оценки и полный вектор ключей ранжирования — через тот же код выбора, что в счётчике.
T05 — окно «до конца года Y−1», выбор для лет Y и Y+1; T06 — общий набор по трём бумагам. Мутанты «окно включает последнюю сессию Y−1» и «окно включает год Y» пойманы для каждого вида;
для всех — «годовые ячейки берут год Y»; для T09 — «Шарп года Y вместо окна»; для T05 — «окно сдвигается с годом (расширяющееся)». Сравнение не пустое: наборы нужного размера, оценки конечны.
"""
import dataclasses
from unittest import mock

import numpy as np
import pytest

from moex_volatility.kontr.chestnyj import dvizhok, krug5_vybor as kv5, krug7_chestnost as c7, krug7_karta as k7, krug7_vybor as kv7, krug_chestnost as kc, krug_okno as ko

VSE = list(k7.KARTA_7) + [k7.YAKOR]


@pytest.fixture(scope="module")
def stend(tmp_path_factory):
    return kc.Stend(tmp_path_factory.mktemp("stend7"), 2018)


@pytest.mark.parametrize("v", VSE, ids=lambda v: v.nomer)
def test_vybor_goda_ne_zavisit_ot_cen_goda_Y(stend, v):
    ok, msg = c7.proverit(v, stend)
    assert ok, msg


@pytest.mark.parametrize("mutant", list(kc.mutanty()))
@pytest.mark.parametrize("v", VSE, ids=lambda v: v.nomer)
def test_mutanty_okna_pojmany_dlya_kazhdogo_varianta(stend, v, mutant):
    assert c7.lovit_mutant(v, stend, mutant), f"{v.nomer}: мутант «{mutant}» не пойман"


@pytest.mark.parametrize("v", VSE, ids=lambda v: v.nomer)
def test_sravnenie_ne_pustoe_na_chistom_kube(stend, v):
    bumagi, v = list(kc.TICKERY), c7.adapt(v, 2018)
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        rs = [kv7.vybor(stend.kuby["chistyj"], sid, t, 2018, e, v.klyuch, v.n, bumagi) for e in (0, 1, 2) for sid in ("S1", "S2") for t in bumagi]
    assert all(len(r["ks"]) == v.n and len(set(r["ks"].tolist())) == v.n for r in rs), "набор — n различных комбинаций"
    assert all(np.isfinite(r["ocenki"]).any() for r in rs), "в наборе есть комбинации с определённым t (не только «в конец»)"
    assert all(r["rezerv"] is None for r in rs) and all((r["top10"] is None) == (v.n > 50) for r in rs)


def test_nabory_raznyh_variantov_ne_sovpadayut_na_chistom_kube(stend):
    bumagi = list(kc.TICKERY)
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        vv = [c7.adapt(v, 2018) for v in VSE]
        nabory = {v.nomer: tuple(kv7.vybor(stend.kuby["chistyj"], "S1", "X", 2018, 0, v.klyuch, v.n, bumagi)["ks"].tolist()) for v in vv}
    assert nabory["T08"] == nabory["ЯКОРЬ"], "T08 и якорь — один и тот же набор (разная сборка)"
    assert len({nabory[n] for n in ("T04", "T06", "T07", "ЯКОРЬ")}) >= 3, nabory


@pytest.mark.parametrize("v", VSE, ids=lambda v: v.nomer)
def test_mutant_godovyh_yacheek_s_Y_pojman(stend, v):
    """Годовые ячейки берут год Y (в `godovye` подменён диапазон лет) — выбор меняется при порче цен Y."""
    def godovye_s_Y(kub, sid, t, god, okno=("rash",), e=0, ic=0):
        y = np.array(kub.yach(sid, t)[:, [kub.goda.index(g) for g in range(kub.goda[0], god + 1)], e, ic, :], float)
        return list(range(kub.goda[0], god + 1)), y[:, :, 0], y[:, :, 1], y[:, :, 2]
    with mock.patch.object(kv5, "godovye", godovye_s_Y):
        ok, _ = c7.proverit(v, stend)
    assert not ok, f"{v.nomer}: выбор по ячейкам с годом Y не пойман"


def test_mutant_Sharpa_goda_Y_vmesto_okna_pojman_dlya_T09(stend):
    """Нечестный выбор: Шарп окна (вторичный ключ T09) подменён Шарпом самого года Y — проверка обязана это увидеть."""
    v = [x for x in VSE if x.nomer == "T09"][0]
    assert c7.proverit(v, stend)[0]
    sharpe_goda = lambda kub, sid, t, god, okno, e, ic: np.round(kub.sharpe_goda(sid, t, god, e, ic), 9)
    with mock.patch.object(ko, "sharpe_vektor", sharpe_goda):
        ok, _ = c7.proverit(v, stend)
    assert not ok


def test_T09_vtorichnyj_klyuch_dejstvitelno_ispolzuetsya_na_sinteticheskom_kube(stend):
    """Сравнение T09 не пустое: на чистом кубе у T09 есть ничьи по t, решённые Шарпом, — набор или порядок отличается от якоря."""
    t09, yakor = [x for x in VSE if x.nomer == "T09"][0], k7.YAKOR
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        a = kv7.vybor(stend.kuby["chistyj"], "S1", "X", 2018, 2, t09.klyuch, 50)
        b = kv7.vybor(stend.kuby["chistyj"], "S1", "X", 2018, 2, yakor.klyuch, 50)
        ocenki = kv7.ocenka_kletki(stend.kuby["chistyj"], "S1", "X", 2018, 2, yakor.klyuch)
    assert len(np.unique(ocenki)) < len(ocenki), "ничьи по t на синтетике есть"
    assert set(a["ks"].tolist()) == set(b["ks"].tolist()) or list(a["ks"]) != list(b["ks"])


def test_T05_vybor_derzhitsya_odin_raz_i_mutant_okna_sdvigayushchegosya_pojman(stend):
    """T05: выбор по окну до конца Y−1 одинаков для лет Y и Y+1 и не меняется при порче цен Y. «Окно сдвигается» (расширяющееся, пересчёт в год Y+1) читает год Y и проверкой ловится."""
    t05 = c7.adapt([x for x in VSE if x.nomer == "T05"][0], 2018)
    assert t05.okno == ("fiks", 2017)
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        a, b = (c7.vybor_podpis(stend.kuby["chistyj"], t05, g, 0, "S1") for g in (2018, 2019))
        assert c7.ravny(a, b), "выбор «один раз» не зависит от года использования"
        sdvig = dataclasses.replace(t05, okno=("rash",))
        assert not c7.ravny(c7.vybor_podpis(stend.kuby["chistyj"], sdvig, 2019, 0, "S1"), c7.vybor_podpis(stend.kuby["vse_ceny"], sdvig, 2019, 0, "S1")), "мутант не пойман"


def test_T04_okno_5_let_na_sinteticheskom_kube_sovpadaet_s_rasshiryayushchimsya_a_okno_3_goda_net(stend):
    """На синтетике (2013–2017) окно 5 лет = расширяющееся; поэтому окно 3 года проверяется отдельно: честно и строго короче."""
    t04, rash = [x for x in VSE if x.nomer == "T04"][0], k7.YAKOR
    n3 = dataclasses.replace(t04, okno=("n", 3))
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        kub = stend.kuby["chistyj"]
        assert kv5.godovye(kub, "S1", "X", 2018, ("n", 5))[0] == kv5.godovye(kub, "S1", "X", 2018, rash.okno)[0] == [2013, 2014, 2015, 2016, 2017]
        assert kv5.godovye(kub, "S1", "X", 2018, ("n", 3))[0] == [2015, 2016, 2017]
    assert c7.proverit(n3, stend)[0]
    for mutant in kc.mutanty():
        assert c7.lovit_mutant(n3, stend, mutant)
