"""K55: `razryv_otkr.zapas_do_celi` x (%) — сделка открывается, только если запас от фактической цены входа E до цели U не меньше x: длинная (U − E) / E · 100, короткая (E − U) / E · 100.
E — открытие первого бара (закрытие t) либо открытие второго бара (следующий бар). История `K.ISTORIYA` (C(D−1) = 101), цель 0,5: открытие 98,98 → U = 99,99; открытие 103 → U = 102.
У дня D бар 0 закрывается не на открытии бара 1: закрытие первого бара ≠ цена входа при следующем баре."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k55 as H
from moex_volatility.kontr.pravila import variant, zapas_do_celi

DL = dict(o=98.98, c1=99.50, o2=98.80)                      # длинная: U = 99,99; запас при E = o: 1,0204 %, при E = o2: 1,2045 %, от закрытия бара 0: 0,4925 %
KR = dict(o=103.0, c1=102.5, o2=103.4)                      # короткая: U = 102; E = o: 0,9709 %, E = o2: 1,3540 %, от закрытия бара 0: 0,4878 %
U_DL, U_KR = 99.99, 102.0


def vh(d, x, e):
    r = H.H.vhod(H.dd_zapas(**d), H.p_zapas(x), e)
    return r


def est(d, x, e):
    return vh(d, x, e) is not None


@pytest.mark.parametrize("d,U,s", [(DL, U_DL, 1), (KR, U_KR, -1)], ids=["dlinnaya", "korotkaya"])
def test_zapas_izvestnyj_otvet_zakrytie_t_i_sleduyushchij_bar(d, U, s):
    E0, E1 = d["o"], d["o2"]
    z0, z1 = H.zapas_ruchnoj(E0, U, s), H.zapas_ruchnoj(E1, U, s)
    assert 0.9 < z0 < 1.1 and 1.2 < z1 < 1.4                                                         # контроль чисел: см. docstring
    assert est(d, z0 * 0.999, 0) and not est(d, z0 * 1.001, 0)                                       # e = 0: цена входа — открытие первого бара
    assert est(d, z1 * 0.999, 1) and not est(d, z1 * 1.001, 1)                                       # e = 1: цена входа — открытие второго бара


@pytest.mark.parametrize("d", [DL, KR], ids=["dlinnaya", "korotkaya"])
def test_vhod_po_otkrytiyu_vtorogo_bara_a_ne_po_zakrytiyu_pervogo(d):
    """x = 0,75: от открытия второго бара запас больше (сделка есть), от закрытия первого бара — 0,49 % (сделки не было бы)."""
    r = vh(d, 0.75, 1)
    assert r is not None and r[0] == 12 * 6 + 1 and r[1] == d["o2"]


def test_zapas_ot_E_a_ne_ot_otkrytiya_dnya():
    """x = 1,1 %: при следующем баре запас 1,2045 % (E = 98,80) — сделка есть; от открытия дня (98,98) запас 1,0204 % сделки не дал бы; при закрытии t E = открытие дня — сделки нет."""
    assert est(DL, 1.1, 1) and not est(DL, 1.1, 0)


def test_zapas_v_procentah_ot_E():
    x = H.zapas_ruchnoj(DL["o"], U_DL, 1)
    assert abs(x - 1.0204) < 1e-3 and zapas_do_celi.zapas(DL["o"], U_DL, 1) == pytest.approx(x, rel=1e-12)
    assert zapas_do_celi.zapas(KR["o"], U_KR, -1) == pytest.approx(H.zapas_ruchnoj(KR["o"], U_KR, -1), rel=1e-12)
    assert zapas_do_celi.zapas(100.0, 99.0, 1) < 0 < zapas_do_celi.zapas(100.0, 99.0, -1)             # цель с другой стороны от цены входа — запас отрицателен


def test_granica_vklyuchena():
    x = zapas_do_celi.zapas(DL["o"], U_DL, 1)
    assert zapas_do_celi.otkryvat(x, DL["o"], U_DL, 1) and not zapas_do_celi.otkryvat(float(np.nextafter(x, 1e9)), DL["o"], U_DL, 1)


def test_bez_polya_sdelka_idet():
    assert H.H.vhod(H.dd_zapas(**DL), H.H.pravila_s(okno=5, porog=1.5), 0) is not None


def test_sdelka_ne_otkryta_komissii_net():
    """17 бумаг, у шести сигнал с запасом ≈ 1,7 %: при x = 1 комиссия есть у всех шести; при x = 50 сделок нет ни по одной, комиссия и позиция везде нулевые; без поля — комиссия есть."""
    import kontr_pr_k51 as T
    dni = T.dni17({t: -3.0 for t in T.BUMAGI[:6]})
    schet = lambda p: T.baru17(T.istochnik(dni), p, None, tuple(dni))
    kom = lambda x: {t: float(x[2][0][t].sum()) for t in dni}
    assert all(k > 0 for t, k in kom(schet(T.pravila())).items() if t in T.BUMAGI[:6])
    assert all(k > 0 for t, k in kom(schet(T.pravila(zapas_do_celi=1.0))).items() if t in T.BUMAGI[:6])
    x = schet(T.pravila(zapas_do_celi=50.0))
    assert all(k == 0.0 for k in kom(x).values()) and all(float(abs(a).sum()) == 0.0 for a in x[0][0].values()) and all(len(a[0]) == 0 for a in x[3][0].values())


def test_otbor_posle_maks_signalov():
    import kontr_pr_k51 as T
    z = {t: -3.0 for t in T.BUMAGI[:6]}
    dni = T.dni17(z)
    assert set(T.sd17(dni, T.pravila(maks_signalov=5, zapas_do_celi=0.1))) == set()                  # 6 сигналов до отбора > 5 — сделок нет
    assert set(T.sd17(dni, T.pravila(maks_signalov=6, zapas_do_celi=0.1))) == set(T.BUMAGI[:6])
    assert set(T.sd17(dni, T.pravila(maks_signalov=6, zapas_do_celi=50.0))) == set()                 # отбор убирает все, счёт сигналов (6 ≤ 6) от него не зависит


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("d", [DL, KR], ids=["dlinnaya", "korotkaya"])
def test_chestnost_porcha_posle_resheniya(d, e, seed):
    """Порча всего после цены входа (e = 0: бары с 1-го; e = 1: high, low, close второго бара и бары с 3-го) и следующих дней не меняет бар, цену входа и сторону."""
    dd = H.dd_zapas(**d, posle=[K.pl(100.0)])
    ref = H.H.vhod(dd, H.p_zapas(0.75), e)
    assert ref is not None
    isp = H.isportit_posle(dd, 6, 1 + e, seed, ostavit_otkrytie=(e == 1))
    assert H.H.vhod(isp, H.p_zapas(0.75), e) == ref


def test_kontrol_cena_vhoda_menyaet_otbor():
    assert est(DL, 1.1, 1) and not est(dict(DL, o2=99.5), 1.1, 1)                                    # открытие второго бара выше — запас меньше


@pytest.mark.parametrize("x", [0, -1, 0.0, float("nan"), float("inf"), True, "1"])
def test_oshibki_znacheniya(x):
    with pytest.raises(variant.VariantOshibka):
        H.p_zapas(x)


def test_trebuet_cel():
    with pytest.raises(variant.VariantOshibka):
        H.T49.pravila(okno=5, porog=1.5, cel=None, zapas_do_celi=0.5)
