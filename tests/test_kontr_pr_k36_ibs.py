"""K36, поле `dop.ibs`: известные ответы (b = (C − L) / (H − L); длинная при b ≤ порога, короткая при b ≥ 1 − порога; границы включены; H = L — вход закрыт; выход не меняется),
независимая формула по случайным барам, честность (порча баров после бара t сигнал не меняет, порча бара t — меняет). Бар 25: закрытие 90 (длинная база) либо 110 (короткая база)."""
import numpy as np
import pytest

import kontr_pr_k36 as K
from moex_volatility.kontr.pravila import ibs

IB = {"ibs": {"porog": 0.1}}


def s25(b25, dop=IB, **kw):
    return int(K.gotov(K.df_bary(K.bary_t(b25)), dop, **kw).sig[25])


def test_baza_i_blok_null_ne_menyayut_signala():
    n = K.gotov(K.df_bary(K.bary_t((100.0, 100.0, 80.0, 90.0))))
    assert np.flatnonzero(n.sig).tolist() == [25] and n.sig[25] == 1


@pytest.mark.parametrize("b25,ozhidaemoe", [
    ((100.0, 100.5, 89.5, 90.0), 1),         # b = 0,5/11 = 0,045 ≤ 0,1
    ((95.0, 99.0, 89.0, 90.0), 1),           # b = 0,1 ровно — граница включена
    ((95.0, 100.0, 80.0, 90.0), 0),          # b = 0,5
    ((100.0, 91.0, 80.0, 90.0), 0),          # b = 10/11 — у верхней границы диапазона, длинная закрыта
    ((90.0, 90.0, 90.0, 90.0), 0),           # H = L — вход закрыт
])
def test_dlinnaya(b25, ozhidaemoe):
    assert s25(b25) == ozhidaemoe


@pytest.mark.parametrize("b25,ozhidaemoe", [
    ((100.0, 111.0, 101.0, 110.0), -1),      # b = 9/10 = 0,9 = 1 − 0,1 — граница включена
    ((100.0, 111.0, 100.0, 110.0), -1),      # b = 10/11 ≥ 0,9
    ((100.0, 115.0, 109.0, 110.0), 0),       # b = 1/6
    ((110.0, 110.0, 110.0, 110.0), 0),       # H = L
])
def test_korotkaya(b25, ozhidaemoe):
    assert s25(b25) == ozhidaemoe


def test_porog_i_granica_na_shag_vnutr():
    assert s25((95.0, 99.0, 89.0, 90.0), {"ibs": {"porog": float(np.nextafter(0.1, 0.0))}}) == 0
    assert s25((95.0, 99.0, 89.0, 90.0), {"ibs": {"porog": 0.5}}) == 1 and s25((95.0, 100.0, 80.0, 90.0), {"ibs": {"porog": 0.5}}) == 1      # 0,5 ≤ 0,5
    assert s25((100.0, 115.0, 109.0, 110.0), {"ibs": {"porog": 0.2}}) == 0 and s25((100.0, 115.0, 109.0, 110.0), {"ibs": {"porog": 0.5}}) == 0


def test_vyhod_ne_menyaetsya():
    b25 = (100.0, 100.5, 89.5, 90.0)
    a, b = K.gotov(K.df_bary(K.bary_t(b25))), K.gotov(K.df_bary(K.bary_t(b25)), IB)
    assert np.array_equal(a.vyh, b.vyh) and np.array_equal(a.sig, b.sig)


def test_ryad_nezavisimaya_formula():
    rng = np.random.default_rng(4)
    c = 100.0 + rng.normal(0, 2, 200)
    h, l = c + rng.uniform(0, 3, 200), c - rng.uniform(0, 3, 200)
    h[::17], l[::17] = c[::17], c[::17]                    # H = L
    ozh = np.array([np.nan if h[i] == l[i] else (c[i] - l[i]) / (h[i] - l[i]) for i in range(200)])
    assert np.allclose(ibs.ryad(h, l, c), ozh, equal_nan=True)


def test_chestnost_budushchie_bary_ne_vliyayut_bar_t_vliyaet():
    b = K.bary_t((100.0, 100.5, 89.5, 90.0))
    ispor = [tuple(x * 1.3 for x in bar) if i > 25 else bar for i, bar in enumerate(b)]
    assert np.array_equal(K.gotov(K.df_bary(b), IB).sig[:26], K.gotov(K.df_bary(ispor), IB).sig[:26])
    ispor_t = list(b)
    ispor_t[25] = (100.0, 100.5, 80.0, 90.0)               # диапазон бара t шире — b = 10/20,5 > 0,1: сигнал пропадает
    assert K.gotov(K.df_bary(ispor_t), IB).sig[25] == 0 and K.gotov(K.df_bary(b), IB).sig[25] == 1
