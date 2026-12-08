"""K51, честность: порча баров после момента решения и будущих дней не меняет отбор и размер.
`ves.storony` и `cel_posle` — решение по открытию первого бара дня D и дням ≤ D−1 (порча баров дня D с номера 2 и следующих дней не меняет сторону, бар и цену входа и размер);
`oborot_rang` — объёмы дня D и позже, а также бары дня D с номера 2 не меняют отбор; `mediana_maks` — закрытие, high, low и объём первого бара дня D, остальные бары дня D и следующие дни не меняют m и отбор.
Контроли: порча момента решения (открытие дня D, объём последнего дня окна) меняет результат."""
import numpy as np
import pytest

import kontr_pr_k48 as T48
import kontr_pr_k50 as T50
import kontr_pr_k51 as T
from moex_volatility.kontr.pravila import mediana_razryva as mr

VN, VV = T50.VN, T50.T.VVERH
ST = {"dlinnye": 0.5, "korotkie": 1.5}
CP = {"vremya": "10:50", "cel": 0.25}
DL = T50.dd_(T50.den(VN, b1=(VN, 99.0, VN, VN)))
KR = T50.dd_(T50.den(VV, b0=(VV,) * 4, b1=(VV, VV, 103.0, VV)))
TRI = {"AFLT": -3.0, "SBER": -3.0, "TATN": 3.0}


def vhod(dd, p, e):
    """(бар входа, цена входа, сторона, размер) первой сделки одной бумаги."""
    t = T50.T.sd(T50.T.ist(dd), p, e)[0]
    return (t[0], round(float(t[1]), 9), t[4], t[5] if len(t) > 5 else 1.0)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("dd", [DL, KR], ids=["pokupka", "prodazha"])
def test_ves_storony_i_cel_posle_vhod_i_razmer_ne_zavisyat_ot_barov_posle_vhoda(dd, e, seed):
    for p in (T50.T.pravila(pr_kw={"ves": {"storony": ST}}), T50.T.pravila(cel_posle=CP)):
        ref = vhod(dd, p, e)
        assert vhod(T50.isportit(dd, 6, e + 2, seed), p, e) == ref
    assert vhod(dd, T50.T.pravila(pr_kw={"ves": {"storony": ST}}), e)[3] == (ST["dlinnye"] if dd is DL else ST["korotkie"])


def test_kontrol_otkrytie_dnya_d_menyaet_cenu_vhoda_i_razmer_storony():
    p = T50.T.pravila(pr_kw={"ves": {"storony": ST}})
    dd2 = [list(d) for d in DL]
    dd2[6][0] = (VV, VV, VV, VV)                                                                              # открытие дня D выше вчерашнего закрытия — сторона и размер другие
    a, b = vhod(DL, p, 0), vhod(dd2, p, 0)
    assert a[1] != b[1] and a[2] == 1.0 and b[2] == -1.0 and a[3] == ST["dlinnye"] and b[3] == ST["korotkie"]


def porcha17(dni, k, bar, seed):
    return {t: T50.isportit(dd, k, bar, seed) for t, dd in dni.items()}


@pytest.mark.parametrize("seed", range(5))
def test_oborot_rang_porcha_dnya_d_i_obemov_ne_menyaet_otbor(seed):
    p = lambda: T.pravila(oborot_rang={"okno": 5, "luchshie": 3})
    rng = np.random.default_rng(seed)
    kv = {t: float(rng.uniform(1e3, 1e9)) for t in T.BUMAGI}
    baza = lambda t, d, b: 1e5 * (T.BUMAGI.index(t) + 1)
    z = TRI | {"RTKM": -3.0, "TATN": -3.0}
    ref = T.sd17(T.dni17(z), p(), baza)
    bad = T.sd17(porcha17(T.dni17(z), 24, 2, seed), p(), lambda t, d, b: kv[t] if d >= 24 else baza(t, d, b))
    assert ref == bad and set(ref) == {"SBER", "TATN", "RTKM"}                                              # AFLT с сигналом, но не в тройке по обороту


def test_kontrol_oborot_rang_obem_poslednego_dnya_okna_menyaet_otbor():
    z = {t: -3.0 for t in T.BUMAGI}
    baza = lambda t, d, b: 1e5 * (T.BUMAGI.index(t) + 1)
    plohoj = lambda t, d, b: 1e12 if (t == "AFLT" and d == 23) else baza(t, d, b)
    p = lambda: T.pravila(oborot_rang={"okno": 5, "luchshie": 3})
    assert "AFLT" not in T.sd17(T.dni17(z), p(), baza) and "AFLT" in T.sd17(T.dni17(z), p(), plohoj)


@pytest.mark.parametrize("seed", range(5))
def test_mediana_maks_porcha_pervogo_bara_posle_otkrytiya_i_dnya_d_ne_menyaet_m_i_otbor(seed):
    z = {t: -3.0 for t in T.BUMAGI[:9]}
    dni = T.dni17(z)
    bad = porcha17(dni, 24, 1, seed)
    rng = np.random.default_rng(seed)
    for t, dd in bad.items():
        o = dd[24][0][0]
        dd[24][0] = (o, o * 1.1, o * 0.9, o * float(rng.uniform(0.9, 1.1)))                                  # открытие первого бара прежнее, остальное первого бара — другое
    p = lambda: T.pravila(mediana_maks=3.5)
    ref_m = mr.tablica(T.istochnik(dni), p(), False, "osnovnaya")[1][-1]
    bad_m = mr.tablica(T.istochnik(bad), p(), False, "osnovnaya")[1][-1]
    assert ref_m == bad_m and T.sd17(dni, p()) == T.sd17(bad, p()) and len(T.sd17(dni, p())) == 9


def test_kontrol_mediana_maks_otkrytie_pervogo_bara_menyaet_m():
    dni = T.dni17({t: -3.0 for t in T.BUMAGI[:9]})
    m0 = mr.tablica(T.istochnik(dni), T.pravila(mediana_maks=1.0), False, "osnovnaya")[1][-1]
    dni["AFLT"] = dni["AFLT"][:-1] + [T48.den(101.0)]                                                        # одна из девяти бумаг открылась без разрыва: 8 × (−3) и 9 × 0 — медиана 0
    m1 = mr.tablica(T.istochnik(dni), T.pravila(mediana_maks=1.0), False, "osnovnaya")[1][-1]
    assert m0 == pytest.approx(-3.0, abs=1e-9) and m1 == pytest.approx(0.0, abs=1e-9)
