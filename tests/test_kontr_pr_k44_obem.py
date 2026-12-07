"""K44, `razryv_otkr.obem_otkr`: известные ответы (`kontr_pr_k44`: объём первого бара дней 0…5 — 1, 10, 20, 30, 40, 50; `okno` 5 → M(D) = медиана дней 1…5 = 30; ρ = V(D) / 30).
Сделка — (бар входа, цена входа, бар выхода, цена выхода, сторона). «Закрытие t» (e = 0): вход по закрытию первого бара (бар 72), цель — с бара 73; «следующий бар» (e = 1): вход по открытию бара 73, как прежде."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k44 as T
import kontr_pr_k42 as T42
from moex_volatility.kontr.pravila import obem_otkr, razryv_otkr, variant, vnutridnevnye as vn

MAKS = {"okno": 5, "maks": 1.5}
MIN = {"okno": 5, "min": 1.5}
E0, E1 = [(72, 95.2, 83, 96.0, 1)], [(73, 95.2, 83, 96.0, 1)]


@pytest.mark.parametrize("e,ozhid", [(0, E0), (1, E1)])
def test_dlinnaya_pri_dopuske_vhod_po_zakrytiyu_pervogo_bara_ili_otkrytiyu_vtorogo(e, ozhid):
    assert T.sdelki_ob(T.DL, 45.0, e, obem=MAKS) == ozhid


@pytest.mark.parametrize("e,ozhid", [(0, [(72, 106.8, 83, 106.0, -1)]), (1, [(73, 106.8, 83, 106.0, -1)])])
def test_korotkaya(e, ozhid):
    assert T.sdelki_ob(T.KR, 45.0, e, obem=MAKS) == ozhid


@pytest.mark.parametrize("e", [0, 1])
def test_bez_polya_vhod_pochti_prezhnij(e):
    """Контроль: без `obem_otkr` вход — по открытию первого бара (e = 0, бар 72, цена 95,0) либо второго (e = 1)."""
    assert T.sdelki_ob(T.DL, 45.0, e) == ([(72, 95.0, 83, 96.0, 1)] if e == 0 else E1)


@pytest.mark.parametrize("vD,maks_ok,min_ok", [(44.9, True, False), (45.0, True, True), (45.1, False, True), (60.0, False, True), (0.0, True, False)])
def test_granica_otnosheniya_vklyuchena(vD, maks_ok, min_ok):
    """ρ = vD / 30: граница 1,5 (V = 45) включена и для `maks`, и для `min`."""
    assert bool(T.sdelki_ob(T.DL, vD, 0, obem=MAKS)) is maks_ok
    assert bool(T.sdelki_ob(T.DL, vD, 0, obem=MIN)) is min_ok


def test_okno_ne_vklyuchaet_den_D_i_ne_sdvinuto():
    """V(D) = 60 при M = 30 (ρ = 2): `maks` 1,5 отказывает. Окно с днём D (дни 2…6) дало бы M = 40 (ρ = 1,5 — допуск), окно на день раньше (дни 0…4) — M = 20 (ρ = 3)."""
    assert T.sdelki_ob(T.DL, 60.0, 0, obem=MAKS) == []
    assert T.sdelki_ob(T.DL, 60.0, 0, obem={"okno": 5, "min": 2.5}) == []                  # ρ = 2 < 2,5; окно на день раньше дало бы 3 ≥ 2,5
    assert T.sdelki_ob(T.DL, 60.0, 0, obem={"okno": 5, "min": 1.9}) == E0                  # ρ = 2 ≥ 1,9


def test_mediana_a_ne_srednee():
    """Дни 1…5: 10, 20, 30, 40, 1000 — медиана 30, среднее 220: V = 45 даёт ρ = 1,5 (а не 0,2)."""
    ist = T.ist_ob(T.DL, 45.0, (1.0, 10.0, 20.0, 30.0, 40.0, 1000.0))
    assert T.sdelki(ist, T.pravila(obem=MIN)) == E0


def test_nehvatka_okna_i_nulevaya_mediana_i_net_obyoma():
    assert T.sdelki_ob(T.DL, 45.0, 0, obem={"okno": 6, "min": 1.5}) != []                  # окно 6 дней (0…5): M = 25, ρ = 1,8
    assert T.sdelki_ob(T.DL, 45.0, 0, obem={"okno": 7, "min": 1.5}) == []                  # прошлых дней всего 6 — окна нет
    assert T.sdelki_ob(T.DL, 45.0, 0, obem={"okno": 7, "maks": 99.0}) == []
    assert T.sdelki_ob(T.DL, 45.0, 0, vist=(0.0,) * 6, obem=MIN) == []                     # M = 0 — сигнала нет (и для min, где ρ = inf прошло бы)
    assert T.sdelki_ob(T.DL, 45.0, 0, vist=(0.0,) * 6, obem=MAKS) == []
    assert T.sdelki_ob(T.DL, float("nan"), 0, obem=MAKS) == []                              # объём первого бара дня D не определён


def test_objom_drugih_barov_ne_vlyaet():
    """Объём бара 1 дня D и баров истории (кроме первых) на отбор не влияет."""
    df = T.df_ob(T42.dni(T.DL), T.VIST + (45.0,))
    df.loc[df.index[73], "volume"] = 1e12
    assert T.sdelki(T.ist_iz(df), T.pravila(obem=MAKS)) == E0


def test_cel_v_pervom_bare_otmenyaet_pri_zakrytii_t_no_ne_pri_sleduyushchem_bare():
    den = T42.den_(T.DL, b0=(95.0, 98.0, 94.5, 95.2))                               # high первого бара = U = 98
    assert T.sdelki_ob(den, 45.0, 0, obem=MAKS) == []
    assert T.sdelki_ob(den, 45.0, 1, obem=MAKS) == E1                                        # вход по открытию второго бара: цель с него


def test_cel_v_pervom_bare_korotkaya():
    den = T42.den_(T.KR, b0=(107.0, 107.5, 104.0, 106.8))                                    # low = U = 104
    assert T.sdelki_ob(den, 45.0, 0, obem=MAKS) == []


def test_cel_s_bara_posle_pervogo_vyhod_po_urovnyu():
    den = T42.den_(T.DL, b4=(96.0, 98.5, 96.0, 98.0))
    assert T.sdelki_ob(den, 45.0, 0, obem=MAKS) == [(72, 95.2, 76, 98.0, 1)]
    assert T.sdelki_ob(den, 45.0, 1, obem=MAKS) == [(73, 95.2, 76, 98.0, 1)]


def test_bez_celi_vyhod_po_vremeni_i_zakrytiyu():
    p = K.pravila("razryv_otkr", {**T.blok(obem=MAKS), "cel": None, "vyhod_vremya": "10:30"}, "S1")
    assert T.sdelki(T.ist_ob(T.DL, 45.0), p, 0) == [(72, 95.2, 76, 96.0, 1)]                  # 10:30 — бар 4 дня (76)


def test_dohod_pervogo_bara_pri_zakrytii_t_nol(monkeypatch):
    """Вход по закрытию первого бара: доход бара входа ln(c / c) = 0, комиссия — на входе."""
    vh = T.ist_ob(T.DL, 45.0).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    pos, gro, kom, tr = vn.raschet(vh, T.sdelki(T.ist_ob(T.DL, 45.0), T.pravila(obem=MAKS)), 0.0005)
    assert gro[72] == 0.0 and kom[72] == 0.0005 and pos[72] == 1 and tr[0][0] == 72
    assert gro[73] == pytest.approx(np.log(95.8 / 95.2))


def test_oba_s_polosa_doh_i_sila_z():
    p = T42.s2(T42.blok(obem_otkr={"okno": 5, "maks": 1.5}, vchera="protiv"))
    ist = T.ist_iz(T.df_ob(T.dni_zakr(T42.ZAKR, K.pl(98.0))))
    assert len(T.sdelki(ist, p, 0)) == 1
    p2 = T42.s2(T42.blok(obem_otkr={"okno": 5, "min": 1.5}, vchera="protiv"))
    assert T.sdelki(ist, p2, 0) == []                                                        # ρ = 1 < 1,5


def test_maks_signalov_schitaet_signaly_do_otbora():
    """Две бумаги с сигналом: у AFLT V = 45 (допуск), у ALRS V = 60 (отказ). `maks_signalov` 1: сигналов 2 > 1 — сделок нет у обеих; 2 — у AFLT сделка есть."""
    ist = T.ist_iz(T.df_ob(T42.dni(T.DL), T.VIST + (45.0,)), T.df_ob(T42.dni(T.DL), T.VIST + (60.0,)))
    for m, ozhid in ((1, []), (2, E0)):
        p = T.pravila(obem=MAKS, maks_signalov=m)
        ch = razryv_otkr.chislo_signalov(ist, p, False, "osnovnaya", None)
        assert ch[max(ch)] == 2 and sorted(ch.values()) == [2]
        assert T.sdelki(ist, p, 0, ch, "AFLT") == ozhid and T.sdelki(ist, p, 0, ch, "ALRS") == []


def test_ves_i_polosa_doh_zagruzhayutsya_vmeste():
    d = {"id": "t", "den": "osnovnaya", "S1": K.pravila_d("razryv_otkr", T.blok(obem={"okno": 20, "maks": 1.5}, vchera="po", sigma={"maks": 1.0}, maks_signalov=5), ves={"mnozhitel": 2.0}),
         "S2": K.pravila_d("razryv_otkr", T42.blok(obem_otkr={"okno": 20, "min": 1.5}, vchera_sigma={"min": 1.0}, maks_signalov=5), ves={"mnozhitel": 1.6})}
    v = variant.iz_slovarya(d)
    assert v.S2.razryv_otkr.sila == "polosa_doh" and v.S2.razryv_otkr.vchera_sigma.min == 1.0 and v.S2.ves.mnozhitel == 1.6
    assert v.S1.razryv_otkr.obem_otkr == obem_otkr.ObemOtkr(20, 1.5, None) and v.S1.razryv_otkr.vchera == "po" and v.S1.ves.mnozhitel == 2.0


def test_otnoshenie_ruchnoj_raschet():
    """Независимый расчёт ρ: циклы по дням."""
    vist = (3.0, 7.0, 11.0, 2.0, 40.0, 5.0, 9.0)
    ist = T.ist_iz(T.df_ob(T.dni_zakr((100.0,) * 7, K.pl(100.0)), vist))
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    rho = obem_otkr.otnoshenie(vh, vn.Dni(vh), 5)
    for k in range(7):
        if k < 5:
            assert np.isnan(rho[k])
        else:
            assert rho[k] == pytest.approx(vist[k] / sorted(vist[k - 5:k])[2])
