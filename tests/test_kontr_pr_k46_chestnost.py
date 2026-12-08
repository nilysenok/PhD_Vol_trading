"""K46, честность: порча баров после момента решения, будущих дней и чужих бумаг не меняет сигнал и вход; контроли — порча бара решения и баров окна меняет.
`shok`: решение — на закрытии бара b (вход «закрытие t» — по C(b); «следующий бар» — по O(b+1)). `vchera_z` / `vchera_polosa`: решение — до открытия дня D (сигнал по закрытиям дней ≤ D−1).
`ili`: решение — на открытии дня D."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k42 as T42
import kontr_pr_k46 as T
from moex_volatility.kontr.pravila import shok
from test_kontr_pr_k46_vchera import ZAKR_L, den as den_v


def shum(rng, n, lo=80.0, hi=120.0):
    out = []
    for _ in range(n):
        a = rng.uniform(lo, hi, 4)
        out.append((float(a[0]), float(a.max()), float(a.min()), float(a[3])))
    return out


@pytest.mark.parametrize("sila", ["z", "polosa"])
@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("b0", [7, 30, 41])
def test_shok_signal_do_bara_resheniya_ne_zavisit_ot_posleduyushchih_barov(sila, seed, b0):
    dni = T.sluchajnye_bary(np.random.default_rng(seed), 5, shag=0.01)
    p = T.pravila_shok(sila, okno=6, porog=1.0)
    iskh = T.signal_shok(dni, p)
    bary = [b for d in dni for b in d]
    rng = np.random.default_rng(100 + seed)
    bary[b0 + 1:] = shum(rng, len(bary) - b0 - 1)
    isp = T.signal_shok([bary[i:i + 12] for i in range(0, len(bary), 12)], p)
    assert (iskh[0][:b0 + 1] == isp[0][:b0 + 1]).all() and (iskh[1][:b0 + 1] == isp[1][:b0 + 1]).all()
    assert (iskh[0][:b0 + 1] | iskh[1][:b0 + 1]).sum() > 0 or b0 == 7


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("e", [0, 1])
def test_shok_vhod_ne_zavisit_ot_barov_posle_resheniya_i_budushchih_dnej(seed, e):
    rng = np.random.default_rng(seed)
    d0 = T.den_shok(b5=T.VYBROS)
    sluch = shum(rng, 6)                                             # бары 6…11 дня 0 — любые (при e = 1 у бара 6 открытие известно на входе)
    if e == 1:
        sluch[0] = (T.tihij(6)[0],) + sluch[0][1:]
    d0 = d0[:6] + sluch
    s = T.sdelki_shok(K.istochnik([d0, shum(rng, 12), shum(rng, 12)]), T.pravila_shok("z", h=3), e)
    assert s and s[0][:2] == (5, 98.0) if e == 0 else s[0][:2] == (6, T.tihij(6)[0])
    assert s[0][4] == 1


def test_shok_kontrol_porcha_okna_i_bara_resheniya_menyaet_signal():
    """Порча бара 3 в окне (доходность +20 %): σ растёт — выброса в баре 5 уже нет; порча закрытия бара 5 — выброса нет; без порчи — есть."""
    p = T.pravila_shok("z")
    assert T.signal_shok([T.den_shok(b5=T.VYBROS), T.den_shok()], p)[0][5]
    assert not T.signal_shok([T.den_shok(b5=T.VYBROS, b3=(100.0, 120.0, 100.0, 120.0)), T.den_shok()], p)[0][5]
    assert not T.signal_shok([T.den_shok(b5=(100.0, 100.0, 97.9, 99.95)), T.den_shok()], p)[0][5]


def test_shok_chuzhie_bumagi_posle_bara_resheniya_ne_menyayut_chislo_signalov_na_etom_bare():
    """Бумага A и B — выброс в баре 5: число сигналов бара = 2; порча баров B после бара 5 и всего её дня 1 число и вход A не меняет. Контроль: порча самого бара 5 у B меняет число."""
    a = [T.den_shok(b5=T.VYBROS), T.den_shok()]
    p = T.pravila_shok("z", maks=2)
    rng = np.random.default_rng(5)
    b1 = [T.den_shok(b5=T.VYBROS), T.den_shok()]
    b2 = [T.den_shok(b5=T.VYBROS)[:6] + shum(rng, 6), shum(rng, 12)]
    for b in (b1, b2):
        ist = T.ist_dvuh(a, b)
        ch = shok.chislo_signalov(ist, p, False, "osnovnaya")
        assert sorted(ch.values())[-1] == 2
        assert T.sdelki_shok(ist, p, 0, ch)[0][:2] == (5, 98.0)
    ch3 = shok.chislo_signalov(T.ist_dvuh(a, [T.den_shok(), T.den_shok()]), p, False, "osnovnaya")
    assert list(ch3.values()) == [1]


@pytest.mark.parametrize("sila", ["vchera_z", "vchera_polosa"])
@pytest.mark.parametrize("seed", range(5))
def test_vchera_porcha_dnya_d_i_budushchih_dnej_ne_menyaet_signal_dnya_d(sila, seed):
    rng = np.random.default_rng(seed)
    zakr = T.zakr_sluchajnye(rng, 30)
    p = T.pravila_vchera(sila, okno=5, porog=1.0)
    iskh = T.signal_vchera(zakr[:-1], K.pl(zakr[-1]), p)
    D = 18
    dni = [K.pl(c) for c in zakr]
    dni[D:] = [shum(rng, 12) for _ in range(len(dni) - D)]
    vh = K.istochnik(dni).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    from moex_volatility.kontr.pravila import vchera_sila, vnutridnevnye as vn
    isp = vchera_sila.signal(vn.Dni(vh), p.razryv_otkr)
    assert (iskh[0][:D + 1] == isp[0][:D + 1]).all() and (iskh[1][:D + 1] == isp[1][:D + 1]).all()


def test_vchera_vhod_ne_zavisit_ot_barov_posle_otkrytiya_i_kontrol_zakrytiya_d_minus_1():
    rng = np.random.default_rng(3)
    p = T.pravila_vchera("vchera_z")
    d = den_v(95.0, h2=98.5)
    isp = [d[0]] + shum(rng, 11)
    isp[1] = (d[1][0], max(98.5, isp[1][1]), min(98.5, isp[1][2]), d[1][3])           # бар 1: открытие то же
    s = T.sdelki_vchera(ZAKR_L, isp, p, 0)
    assert s and s[0][:2] == (96, 95.0) and s[0][4] == 1
    assert T.sdelki_vchera(ZAKR_L[:-1] + [99.0], den_v(95.0), p, 0) == []             # порча закрытия D−1: r(D−1) = −1 % — сигнала нет


def test_ili_porcha_posle_otkrytiya_ne_menyaet_signal():
    p = T42.s2(T42.blok("z", 5, 1.5, ili={"sila": "polosa_doh", "okno": 5, "porog": 1.0}))
    dni = T42.dni_doh(96.0)
    rng = np.random.default_rng(1)
    dni2 = dni[:-1] + [[dni[-1][0]] + shum(rng, 11)]
    a, b = T42.signal(dni, p.razryv_otkr), T42.signal(dni2, p.razryv_otkr)
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all() and a[0][-1]
