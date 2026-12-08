"""K46: блок `shok` на синтетике с известным ответом — сигнал (сверка с независимой формулой на случайных рядах и руками), время сигнала, вход, цель, выход, одна позиция на бумагу,
`maks_signalov`, исполнение «следующий бар», расчёт позиций."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k46 as T
from moex_volatility.kontr.pravila import shok


def dni_dvuh(**izm):
    return [T.den_shok(**izm), T.den_shok()]


@pytest.mark.parametrize("sila", ["z", "polosa"])
@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("okno", [5, 17])
def test_signal_raven_nezavisimoj_formule(sila, seed, okno):
    dni = T.sluchajnye_bary(np.random.default_rng(seed), 8)
    p = T.pravila_shok(sila, okno=okno, porog=1.0 if sila == "z" else 1.5, s="10:00", do="11:30")
    dl, kr = T.signal_shok(dni, p)
    edl, ekr = T.etalon_shok(dni, okno, p.shok.porog, sila, 600, 690)
    assert (dl == edl).all() and (kr == ekr).all() and edl.sum() + ekr.sum() > 0


def test_okno_idet_cherez_dni_pervye_bary_vhodyat():
    """Окно 30 баров: у баров дня 2 (индексы 24+) окно захватывает дни 0 и 1; сверка с формулой на барах первых часов следующих дней."""
    dni = T.sluchajnye_bary(np.random.default_rng(11), 5)
    p = T.pravila_shok("z", okno=30, porog=0.8, s="09:50", do="11:40")
    dl, kr = T.signal_shok(dni, p)
    edl, ekr = T.etalon_shok(dni, 30, 0.8, "z", 590, 700)
    assert (dl == edl).all() and (kr == ekr).all() and (dl | kr)[30:].sum() > 0 and not (dl | kr)[:30].any()


def test_z_vybros_vniz_i_vverh_dayut_dlinnuyu_i_korotkuyu():
    dl, kr = T.signal_shok([T.den_shok(b5=T.VYBROS), T.den_shok(b6=T.VYBROS_VVERH)], T.pravila_shok("z"))
    assert np.flatnonzero(dl).tolist() == [5] and np.flatnonzero(kr).tolist() == [18]


def test_polosa_probita_etim_barom_a_ne_ranshe():
    """Бар 5 пробивает полосу (закрытие 98 < 99,80), бар 6 закрывается ниже полосы, но предыдущее закрытие уже ниже — сигнала нет."""
    dl, kr = T.signal_shok(dni_dvuh(b5=T.VYBROS, b6=(98.0, 98.1, 97.9, 97.95)), T.pravila_shok("polosa"))
    assert np.flatnonzero(dl).tolist() == [5] and not kr.any()


def test_bar_b_ne_vhodit_v_okno_ruchnoj_raschet():
    """σ окна по барам 0…4 (доходности ±0,1 %) = 0,001095 (ручной расчёт): выброс −2 % > 18σ = 1,97 %, но < 19σ = 2,08 %. Если бы в окно входил сам выброс (σ ≈ 0,009), порог 2σ = 1,8 %
    уже при 2σ сигнал был бы, а при 18σ — нет."""
    d = dni_dvuh(b5=T.VYBROS)
    assert T.signal_shok(d, T.pravila_shok("z", porog=18.0))[0][5]
    assert not T.signal_shok(d, T.pravila_shok("z", porog=19.0))[0][5]


def test_vremya_signala_granicy_vklyuchayutsya():
    d = dni_dvuh(b5=T.VYBROS)
    assert T.signal_shok(d, T.pravila_shok("z", s="10:40", do="10:40"))[0][5]
    assert not T.signal_shok(d, T.pravila_shok("z", s="10:50", do="11:40"))[0][5]
    assert not T.signal_shok(d, T.pravila_shok("z", s="09:50", do="10:30"))[0][5]


def test_posledniy_bar_dnya_signala_ne_daet():
    for i in (10, 11):
        dl, _ = T.signal_shok(dni_dvuh(**{f"b{i}": T.VYBROS}), T.pravila_shok("z"))
        assert bool(dl[i]) == (i == 10)


def test_vhod_zakrytie_t_cel_vnutri_bara():
    """Выброс в баре 5 (C = 98, O = 100): цель U = 98 + 0,5·(100 − 98) = 99; бар 6 (high 99,2) — выход по цене цели."""
    p = T.pravila_shok("z", cel=0.5)
    d = dni_dvuh(b5=T.VYBROS, b6=(98.5, 99.2, 98.4, 98.9))
    assert T.sdelki_shok(K.istochnik(d), p, 0) == [(5, 98.0, 6, pytest.approx(99.0), 1)]


def test_sleduyushchij_bar_vhod_po_otkrytiyu_b_plyus_1():
    p = T.pravila_shok("z", cel=0.5)
    d = dni_dvuh(b5=T.VYBROS, b6=(98.5, 99.2, 98.4, 98.9))
    assert T.sdelki_shok(K.istochnik(d), p, 1) == [(6, 98.5, 6, pytest.approx(99.0), 1)]


def test_vyhod_po_vremeni_cherez_uderzhanie_bez_celi():
    p = T.pravila_shok("z", h=3)
    ist = K.istochnik(dni_dvuh(b5=T.VYBROS))
    assert T.sdelki_shok(ist, p, 0) == [(5, 98.0, 8, pytest.approx(100.1), 1)]
    assert T.sdelki_shok(ist, p, 1) == [(6, 100.0, 8, pytest.approx(100.1), 1)]


def test_vyhod_ne_pozzhe_poslednego_bara_dnya():
    p = T.pravila_shok("z", h=5)
    assert T.sdelki_shok(K.istochnik(dni_dvuh(b9=T.VYBROS)), p, 0) == [(9, 98.0, 11, pytest.approx(99.9), 1)]


def test_posledniy_bar_dnya_sdelki_ne_dayot_a_pred_poslednij_dayot_pri_sleduyushchem_bare():
    p = T.pravila_shok("z", h=5)
    assert T.sdelki_shok(K.istochnik(dni_dvuh(b11=T.VYBROS)), p, 0) == [] and T.sdelki_shok(K.istochnik(dni_dvuh(b11=T.VYBROS)), p, 1) == []
    s = T.sdelki_shok(K.istochnik(dni_dvuh(b10=T.VYBROS)), p, 1)
    assert s == [(11, 100.0, 11, pytest.approx(99.9), 1)]            # вход по открытию бара 11 (100,0), выход по его же закрытию (99,9)


def test_korotkaya_i_tolko_dlinnye():
    d = [T.den_shok(b5=T.VYBROS_VVERH), T.den_shok()]
    assert T.sdelki_shok(K.istochnik(d), T.pravila_shok("z"), 0)[0][4] == -1
    assert T.sdelki_shok(K.istochnik(d), T.pravila_shok("z", napravleniya="dlinnye"), 0) == []


def test_pokuda_pozitsiya_otkryta_novye_signaly_propuskayutsya():
    """Выбросы в барах 5 и 7 (второй глубже, σ окна 2…6 ≈ 0,0095): при `uderzhanie` 1 первая сделка закрыта в баре 6 — вторая есть; при 3 позиция открыта до бара 8 — вторая пропущена."""
    sec = (100.0, 100.0, 89.0, 90.0)
    ist = K.istochnik(dni_dvuh(b5=T.VYBROS, b7=sec))
    assert [x[0] for x in T.sdelki_shok(ist, T.pravila_shok("z", h=1), 0)] == [5, 7]
    assert [x[0] for x in T.sdelki_shok(ist, T.pravila_shok("z", h=3), 0)] == [5]


def test_maks_signalov_po_bumagam_v_tom_zhe_bare_ne_zavisit_ot_poryadka():
    a, b = dni_dvuh(b5=T.VYBROS), dni_dvuh(b5=T.VYBROS)
    for obratno in (False, True):
        ist = T.ist_dvuh(a, b, obratno)
        p1, p2 = T.pravila_shok("z", maks=1), T.pravila_shok("z", maks=2)
        ch = shok.chislo_signalov(ist, p1, False, "osnovnaya")
        assert list(ch.values()) == [2]
        assert T.sdelki_shok(ist, p1, 0, ch) == [] and len(T.sdelki_shok(ist, p2, 0, ch)) == 1
    ch2 = shok.chislo_signalov(T.ist_dvuh(a, dni_dvuh(b7=T.VYBROS)), p1, False, "osnovnaya")
    assert sorted(ch2.values()) == [1, 1]                                     # разные бары — каждый бар считается отдельно
    assert len(T.sdelki_shok(T.ist_dvuh(a, dni_dvuh(b7=T.VYBROS)), p1, 0, ch2)) == 1


def test_maks_signalov_bez_chisla_oshibka():
    with pytest.raises(ValueError):
        T.sdelki_shok(K.istochnik(dni_dvuh(b5=T.VYBROS)), T.pravila_shok("z", maks=1), 0)


def test_polosa_sdelka_protiv_dvizheniya():
    s = T.sdelki_shok(K.istochnik(dni_dvuh(b5=T.VYBROS)), T.pravila_shok("polosa", h=3), 0)
    assert s == [(5, 98.0, 8, pytest.approx(100.1), 1)]


def test_raschet_pozicij_daet_ln_cenyi_vyhoda_k_cene_vhoda():
    """Одна сделка: (5, 98, 6, цена цели 99, +1): валовой доход = ln(99 / 98), позиция на конец бара 5 равна 1, комиссия — на вход и на выход."""
    p = T.pravila_shok("z", cel=0.5)
    ist = K.istochnik(dni_dvuh(b5=T.VYBROS, b6=(98.5, 99.2, 98.4, 98.9)))
    pos, gro, kom, sdel = K.baru(ist, p, shok, es=(0,))
    assert gro[0]["AFLT"].sum() == pytest.approx(np.log(99.0 / 98.0)) and pos[0]["AFLT"][5] == 1 and pos[0]["AFLT"][6] == 0
    assert kom[0]["AFLT"].sum() == pytest.approx(2 * K.COMM) and len(sdel[0]["AFLT"][0]) == 1


def test_pustoj_ryad_i_korotkaya_istoriya_sdelok_net():
    assert T.sdelki_shok(K.istochnik([T.den_shok(), T.den_shok()]), T.pravila_shok("z"), 0) == []
    assert T.sdelki_shok(K.istochnik([T.den_shok(b3=T.VYBROS)]), T.pravila_shok("z"), 0) == []     # бар 3 < окна 5: оценки нет
