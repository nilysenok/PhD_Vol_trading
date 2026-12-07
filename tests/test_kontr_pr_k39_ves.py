"""K39, поле `ves.mnozhitel`: известные ответы — позиция, доход и комиссия бумаги и столбцы дохода и комиссии сделок ровно × mnozhitel (индексы баров и стороны те же); дневные ряды и портфель — прежними
функциями; Шарп портфеля при той же серии сделок меняется только через долю ставки (при нулевой ставке не меняется); ошибки загрузки (mnozhitel · maks_signalov > 17, нет maks_signalov, mnozhitel ≤ 1)."""
import numpy as np
import pytest

import kontr_pr_k39 as T
from moex_volatility.kontr import metriki
from moex_volatility.kontr.pravila import pokazateli, variant

SIG = {"AFLT": -5.0, "ALRS": 5.0, "HYDR": -5.0}          # три сигнала дня D: длинная, короткая, длинная
M = 3.4


def porcha(t, dni):
    """День D (индекс 6): последний бар закрывается на 1 % выше открытия — у позиции ненулевой доход (длинная +1 %, короткая −1 %)."""
    o = dni[6][0][0]
    return dni[:6] + [dni[6][:11] + [(o, o * 1.01, o, o * 1.01)], dni[7]]


def sc(m):
    ist, n = T.H.istochnik17(SIG, porcha=porcha)
    return ist, T.ryady(ist, T.variant_ves(m))


@pytest.mark.parametrize("m", [2.0, 3.0, 3.4])
def test_pozicii_dohod_komissiya_i_stolbcy_sdelok_rovno_v_m_raz(m):
    _, (p0, g0, k0, s0) = sc(None)
    _, (p1, g1, k1, s1) = sc(m)
    for e in (0, 1):
        for t in T.BUMAGI:
            for a, b in ((p0, p1), (g0, g1), (k0, k1)):
                assert np.allclose(b[e][t], m * a[e][t], rtol=1e-12, atol=0)
            (a,), (b,) = s0[e][t], s1[e][t]
            assert a.shape == b.shape
            if len(a):
                assert b[:, :2].tolist() == a[:, :2].tolist()                    # бар входа и сторона — те же
                assert np.allclose(b[:, 2:], m * a[:, 2:], rtol=1e-12, atol=0)    # доход и комиссия сделки — × m
    assert sum(len(a[0]) for a in s1[0].values()) == 3 and np.abs(g1[0]["AFLT"]).sum() > 0


def test_dnevnye_ryady_i_srednyaya_sdelka_v_umnozhennyh_edinicah():
    ist, _ = sc(None)
    p0, r0 = T.portfel(ist, T.variant_ves(None))
    p1, r1 = T.portfel(ist, T.variant_ves(M))
    for t in T.BUMAGI:
        assert np.allclose(r1[t]["net"], M * r0[t]["net"], rtol=1e-12, atol=0)
        assert np.allclose(r1[t]["poz"], M * r0[t]["poz"], rtol=1e-12, atol=0)
    assert np.allclose(p1["trading_ret"], M * p0["trading_ret"], rtol=1e-12, atol=0)
    assert np.allclose(p1["ekspoziciya"], M * p0["ekspoziciya"], rtol=1e-12, atol=0)
    _, (_, _, _, s0) = sc(None)
    _, (_, _, _, s1) = sc(M)
    a0, a1 = np.vstack([x[0] for x in s0[0].values() if len(x[0])]), np.vstack([x[0] for x in s1[0].values() if len(x[0])])
    i0, i1 = pokazateli.sdelki_itogi(a0), pokazateli.sdelki_itogi(a1)
    assert i0[0] == i1[0] == 3 and i1[1] == pytest.approx(M * i0[1]) and i1[2] == pytest.approx(M * i0[2])      # число — то же, средняя — × m


def test_sharpe_portfelya_pri_toj_zhe_serii_menyaetsya_tolko_cherez_dolyu_stavki():
    """Пример: те же три сделки, множитель 3,4. Торговый доход и экспозиция × 3,4. Шарп при нулевой ставке — тот же (масштаб сокращается); при ставке, растущей по датам
    (0,05 % … 0,15 % в день), — другой: total = торговый + (1 − эксп)·rf, excess = total − rf = торговый − эксп·rf, а ставка в total не умножается — меняется только доля ставки."""
    ist, _ = sc(None)
    p0, _ = T.portfel(ist, T.variant_ves(None), rf=0.0)
    p1, _ = T.portfel(ist, T.variant_ves(M), rf=0.0)
    s0, s1 = (metriki.pokazateli_portfelya(x)["sharpe_izbytochnyj"] for x in (p0, p1))
    assert s0 == pytest.approx(s1, rel=1e-9) and s0 != 0
    q0, _ = T.portfel(ist, T.variant_ves(None))
    q1, _ = T.portfel(ist, T.variant_ves(M))
    rf = np.linspace(0.5 * T.RF, 1.5 * T.RF, len(q0))
    for q in (q0, q1):
        assert np.allclose(q["total_ret"], q["trading_ret"] + (1 - q["ekspoziciya"]) * rf)
    w0, w1 = (metriki.pokazateli_portfelya(x)["sharpe_izbytochnyj"] for x in (q0, q1))
    assert abs(w1 - w0) > 1e-3 * abs(w0)                       # Шарп другой — через долю ставки
    ozhid = float(np.mean(q1["trading_ret"] - q1["ekspoziciya"] * rf) * np.sqrt(252) / np.std(q1["total_ret"], ddof=1))
    assert w1 == pytest.approx(ozhid, rel=1e-9)
    print(f"Шарп без ставки: {s0:.6f} → {s1:.6f}; со ставкой: {w0:.6f} → {w1:.6f}")


def test_oshibki_zagruzki():
    assert T.variant_ves(3.4, 5).ves.mnozhitel == 3.4                                      # 3,4 · 5 = 17 — граница включена
    assert T.variant_ves(17.0, 1).ves.mnozhitel == 17.0
    for m, ms in ((3.5, 5), (18.0, 1), (2.0, 9)):
        with pytest.raises(variant.VariantOshibka, match="mnozhitel"):
            T.variant_ves(m, ms)
    for m in (1.0, 0.5, 0.0, float("nan")):
        with pytest.raises(variant.VariantOshibka, match="mnozhitel"):
            T.variant_ves(m)
    with pytest.raises(variant.VariantOshibka, match="maks_signalov"):                    # без maks_signalov
        T.H.variant37({}, ves={"mnozhitel": 2.0})
    with pytest.raises(variant.VariantOshibka, match="maks_signalov"):
        T.variant_i(None, ves={"mnozhitel": 2.0})
    with pytest.raises(variant.VariantOshibka):                                            # лишний ключ
        T.H.variant37({"maks_signalov": 5}, ves={"mnozhitel": 2.0, "x": 1})
    assert T.variant_i(3, ves={"mnozhitel": 5.0}).ves.mnozhitel == 5.0                     # с impuls: 5 · 3 = 15 ≤ 17
    with pytest.raises(variant.VariantOshibka, match="mnozhitel"):
        T.variant_i(3, ves={"mnozhitel": 6.0})                                            # 18 > 17
