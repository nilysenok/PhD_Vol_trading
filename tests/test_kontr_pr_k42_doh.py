"""K42, `razryv_otkr.sila = polosa_doh`: известные ответы. Доходности дней 1…5 — +10 %, −10 %, +10 %, −10 %, +10 % (`ZAKR`): m = 0,02, σ (ddof = 1) = √(0,048 / 4) = 0,10954; C(D−1) = 107,811;
при `porog` 1,0 границы g: 0,02 ∓ 0,10954 = −0,08954 / 0,12954, то есть открытие ниже 98,1571 — длинная, выше 121,7773 — короткая (строго). Ручной расчёт — циклами (`kontr_pr_k42.ruchnoj`).
Допуск S2 `sila = z` (варианты AF01–AF04) и ошибки загрузки — здесь же."""
import math

import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k42 as T
from moex_volatility.kontr.pravila import polosa_doh, razryv_otkr, variant

R = razryv_otkr.RazryvOtkr("polosa_doh", 5, 1.0)


def test_ruchnoj_raschet_okna():
    m, s = T.ruchnoj(T.ZAKR, 5, 6)
    assert (m, s) == pytest.approx((0.02, math.sqrt(0.012)), abs=1e-12)
    assert 107.811 * (1 + m - s) == pytest.approx(98.1571, abs=1e-3) and 107.811 * (1 + m + s) == pytest.approx(121.7773, abs=1e-3)
    assert T.ruchnoj(T.ZAKR, 5, 5) is None                                   # доходностей до дня 5 только четыре


@pytest.mark.parametrize("o,dl,kr", [(98.0, True, False), (98.3, False, False), (99.0, False, False), (107.811, False, False), (121.6, False, False), (122.0, False, True)])
def test_polosa_doh_storony_i_granitsy(o, dl, kr):
    """98,0 — ниже нижней границы (98,1571); 99,0 — внутри полосы ddof = 1, но ниже границы при ddof = 0 (99,40); 122,0 выше верхней границы (в логарифмах g меньше границы)."""
    d, k = T.signal(T.dni_doh(o), R)
    assert (bool(d[6]), bool(k[6])) == (dl, kr)
    assert not d[:6].any() and not k[:6].any()                                # дни 0…5: нет окна из пяти доходностей


def test_polosa_doh_signal_sovpadaet_s_ruchnym_dlya_mnogih_o():
    """Для O от 90 до 130 с шагом 0,5 сигнал движка совпадает с независимой формулой (ручной m, σ; g = O / C − 1; строго)."""
    m, s = T.ruchnoj(T.ZAKR, 5, 6)
    for o in np.arange(90.0, 130.0, 0.5):
        g = o / T.ZAKR[5] - 1.0
        d, k = T.signal(T.dni_doh(float(o)), R)
        assert (bool(d[6]), bool(k[6])) == (g < m - s, g > m + s), o


def test_polosa_doh_porog_menyaet_granicu():
    d, _ = T.signal(T.dni_doh(98.0), razryv_otkr.RazryvOtkr("polosa_doh", 5, 1.0))
    d2, _ = T.signal(T.dni_doh(98.0), razryv_otkr.RazryvOtkr("polosa_doh", 5, 1.2))             # граница 107,811·(1 − 0,1114) = 95,8
    assert d[6] and not d2[6]


def test_polosa_doh_storony_strogo():
    """g ровно на границе (m = 0, σ = 0,5, порог 2 → ∓1,0): сигнала нет; чуть дальше — есть."""
    g = np.array([-1.0000001, -1.0, 1.0, 1.0000001])
    dl, kr = polosa_doh.storony(g, 0.0, 0.5, 2.0)
    assert dl.tolist() == [True, False, False, False] and kr.tolist() == [False, False, False, True]


def test_polosa_doh_ploskoe_okno_signala_net():
    """Закрытия постоянны — σ = 0: сигнала нет (как у K28), даже при открытии 95."""
    d, k = T.signal(T.dni_doh(95.0, (100.0,) * 6), R)
    assert not d.any() and not k.any()


def test_polosa_doh_bar_dnya_D_v_okno_ne_vhodit():
    """Плоский день D закрывается в O, и r(D) = g. Если бы r(D) входила в окно, при O = 98,0 границы стали бы ниже −0,126 и сигнала не было бы; на настоящем окне сигнал есть."""
    assert T.signal(T.dni_doh(98.0), R)[0][6]
    assert not T.signal(T.dni_doh(98.0), razryv_otkr.RazryvOtkr("polosa_doh", 5, 1.2))[0][6]


def test_polosa_doh_dvizhok_sdelka():
    """Через движок (`razryv_otkr.baru`): длинная сделка на открытии дня D (бар 72) по 98,0; цель U = 98 + 0,5·(107,811 − 98) = 102,9055 достигается на баре 3 — выход по цене уровня."""
    den = [(98.0, 98.0, 98.0, 98.0)] * 3 + [(98.0, 103.0, 98.0, 100.0)] + [(100.0, 100.0, 100.0, 100.0)] * 8
    x = K.baru(K.istochnik(T.dni_doh(98.0)[:6] + [den]), T.s2(T.blok(cel=0.5)), razryv_otkr, es=(0,))
    (sd,) = x[3][0]["AFLT"]
    assert len(sd) == 1 and sd[0, 0] == T.D0 and sd[0, 1] == 1.0
    assert sd[0, 2] == pytest.approx(math.log(102.9055 / 98.0), abs=1e-9)


# ---- загрузка ----------------------------------------------------------------------------------------------------------------------------------------------------------
def test_s2_sila_z_dopustima_dlya_ae_tipa_vhoda():
    """Варианты AF01–AF04: S2 с `sila = z`, `cel` 1,0, `vyhod_vremya` — загружаются; у S1 по-прежнему только z."""
    for kw in ({"cel": 1.0}, {"cel": 0.5, "vyhod_vremya": "12:00"}, {"cel": 1.0, "vyhod_vremya": "14:00"}, {"okno": 60, "cel": 0.5}):
        r = T.s2(T.blok("z", **{"okno": 20, "porog": 2.0, **kw})).razryv_otkr
        assert r.sila == "z" and (r.okno, r.porog) == (kw.get("okno", 20), 2.0)
    assert T.s2(T.blok("polosa_doh", 60, 2.5, 0.5)).razryv_otkr.sila == "polosa_doh"


def test_oshibki_zagruzki_polosa_doh():
    for kw in ({"maks": 5.0}, {"otnositelno_indeksa": True}, {"otn_10": True}, {"vnutri": 1.0}, {"okno": 4}, {"porog": 0.0}):
        with pytest.raises(variant.VariantOshibka):
            T.s2(T.blok(**kw))
    b = T.blok(cel=0.5)
    with pytest.raises(variant.VariantOshibka, match="sila"):                                    # у S1 только z
        variant.iz_slovarya({"id": "t", "den": "osnovnaya", "S1": K.pravila_d("razryv_otkr", b), "S2": K.pravila_d("razryv_otkr", b)})
