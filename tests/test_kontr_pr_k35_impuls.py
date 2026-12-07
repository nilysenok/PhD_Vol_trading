"""K35, блок `impuls`: известные ответы руками (вход, выход по уровню и по времени, обе стороны, одна сделка в день, нет окна / S = 0 / день короче 10 баров / нет бара `vremya`),
оценки независимой формулой циклами, `z` и `polosa` различаются M. Синтетика: 5 дней истории (импульсы ln 1,01; ln 0,99; …), день D = 5 (база 60 баров), день 6 — плоский."""
import numpy as np
import pytest

import kontr_pr_k35 as K
from moex_volatility.kontr.pravila import impuls, vnutridnevnye as vn

LONG = K.den_i(100.0, 95.0, K.HVOST_DOLG)          # импульс ln 0,95 ≈ −0,051; бар B = 6 (10:50), закрытие P = 95
SHORT = K.den_i(100.0, 106.0, K.HVOST_KOR)         # импульс ln 1,06 ≈ +0,058


def sd_(dni, blok, **kw):
    return K.sdelki(K.impuls_dni(dni), "impuls", blok, impuls, **kw)


def itogo(s, vhod, px, e_b, comm=2):
    return [[float(e_b), float(s), pytest.approx(s * np.log(px / vhod)), comm * K.COMM]]


@pytest.mark.parametrize("sid", ["S1", "S2"])
def test_dlinnaya_vyhod_po_zakrytiyu_dnya(sid):
    """Длинная после падения: «закрытие t» — вход по P = 95 на баре 66; «следующий бар» — по открытию бара 67 (95,2); выход по закрытию последнего бара дня (96,6)."""
    blok = K.ip_("z" if sid == "S1" else "polosa")
    for e, vhod, bar in ((0, 95.0, 66), (1, 95.2, 67)):
        _, x, tr = sd_(LONG, blok, sid=sid, e=e)
        assert tr.tolist() == itogo(1, vhod, 96.6, bar)
        assert np.flatnonzero(x[2][e]["AFLT"]).tolist() == [bar, 71]               # комиссия на входе и на выходе
        assert np.flatnonzero(x[0][e]["AFLT"]).tolist() == list(range(bar, 71))


def test_korotkaya_i_napravleniya():
    for e, vhod in ((0, 106.0), (1, 105.8)):
        tr = sd_(SHORT, K.ip_(), e=e)[2]
        assert tr.tolist() == itogo(-1, vhod, 102.0, 66 + e) and tr[0][2] > 0
        assert len(sd_(SHORT, K.ip_(), e=e, napravleniya="dlinnye")[2]) == 0
        assert len(sd_(LONG, K.ip_(), e=e, napravleniya="dlinnye")[2]) == 1


def test_vyhod_po_urovnyu_s_bara_posle_bara_vhoda():
    """cel 0,5: U = P + 0,5·(O − P) = 97,5. «Закрытие t»: бар 67 (high 97,6) — выход по U; «следующий бар»: бар входа 67 не проверяется, выход на баре 69 по U. В баре B high = 100 ≥ U — в бар входа не выходим."""
    for e, bar, vhod in ((0, 67, 95.0), (1, 69, 95.2)):
        tr = sd_(LONG, K.ip_(cel=0.5), e=e)[2]
        assert tr.tolist() == itogo(1, vhod, 97.5, 66 + e)
    assert sd_(SHORT, K.ip_(cel=0.5), e=0)[2][0][2] == pytest.approx(-np.log(103.0 / 106.0))
    assert sd_(SHORT, K.ip_(cel=0.5), e=1)[2][0][2] == pytest.approx(-np.log(103.0 / 105.8))


def test_ixod_urovnya_po_otkrytiyu_pri_gape_i_vremya():
    """Бар открылся не хуже U — выход по открытию (98 вместо 97,5); при вышедшем времени выход по закрытию бара vyhod_vremya (11:20 — бар 9: 97,0), но уровень раньше."""
    gap = K.den_i(100.0, 95.0, [(95.2, 95.4, 94.8, 95.0), (98.0, 98.5, 97.8, 98.2)] + K.HVOST_DOLG[2:])
    tr = sd_(gap, K.ip_(cel=0.5), e=1)[2]
    assert tr.tolist() == itogo(1, 95.2, 98.0, 67)
    assert sd_(LONG, K.ip_(vyhod_vremya="11:20"), e=0)[2].tolist() == itogo(1, 95.0, 97.0, 66)


def test_vyhod_vremya_ne_ranshe_vhoda():
    """vyhod_vremya 10:50 (бар B): при «закрытии t» вход и выход на одном баре по одной цене (gross 0, две комиссии); при «следующем баре» выход не раньше бара входа 67 (95,5)."""
    assert sd_(LONG, K.ip_(vyhod_vremya="10:50"), e=0)[2].tolist() == itogo(1, 95.0, 95.0, 66)
    assert sd_(LONG, K.ip_(vyhod_vremya="10:50"), e=1)[2].tolist() == itogo(1, 95.2, 95.5, 67)


def test_odna_sdelka_v_den_i_den_bez_signala():
    _, _, tr = sd_(LONG, K.ip_())
    assert len(tr) == 1                                          # D — единственный день с сигналом; день 6 (плоский, I = 0) — нет
    _, _, tr = sd_(K.den_i(100.0, 100.0), K.ip_())
    assert len(tr) == 0


def test_z_i_polosa_razlichayutsya_vkhodom_M():
    """M ≈ +0,00195 > 0: длинная I = ln 0,97 ≈ −0,0305 при пороге 2,9: z (I ≤ −2,9·S = −0,0318) — нет; polosa (I ≤ M − 2,9·S = −0,0298) — да; короткая I = ln 1,03 при 2,6: z да (≥ 0,0285), polosa нет (≥ 0,0304)."""
    imp = [np.log(c) for c in (1.01, 0.99, 1.01, 0.99, 1.01)]
    m, s = sum(imp) / 5, K.sd(imp)
    assert np.log(0.97) <= -2.7 * s and not np.log(0.97) <= -2.9 * s and np.log(0.97) <= m - 2.9 * s
    assert np.log(1.03) >= 2.6 * s and not np.log(1.03) >= m + 2.6 * s
    dl, kr = K.den_i(100.0, 97.0), K.den_i(100.0, 103.0)
    assert len(sd_(dl, K.ip_("z", porog=2.9))[2]) == 0 and len(sd_(dl, K.ip_("polosa", porog=2.9), sid="S2")[2]) == 1
    assert len(sd_(kr, K.ip_("z", porog=2.6))[2]) == 1 and len(sd_(kr, K.ip_("polosa", porog=2.6), sid="S2")[2]) == 0


def test_nuzhno_polnoe_okno_i_S_ne_nol():
    ist = K.istochnik([K.den_i(100.0, c) for c in (101.0, 99.0, 101.0, 99.0)] + [LONG])        # 4 прошлых импульса при okno = 5
    assert len(K.baru(ist, K.pravila("impuls", K.ip_()), impuls)[3][0]["AFLT"][0]) == 0
    ist = K.istochnik([K.den_i(100.0, 101.0)] * 5 + [LONG])                                       # все импульсы равны: S = 0
    assert len(K.baru(ist, K.pravila("impuls", K.ip_()), impuls)[3][0]["AFLT"][0]) == 0
    assert len(sd_(LONG, K.ip_(okno=5))[2]) == 1


def test_den_bez_bara_vremya_i_korotkij_den():
    """Нет бара 11:30 (бар 10) в дне D из 10 баров — сигнала нет, хотя у истории он есть; день из 9 баров (бар 6 есть) сигнала не даёт; импульс дня без B в окна не входит (день пропущен)."""
    gist = [K.den_i(100.0, c, b=10) for c in (101.0, 99.0, 101.0, 99.0, 101.0)]
    assert len(K.sdelki(gist + [K.den_i(100.0, 95.0, b=10, n=10), K.pl(100.0)], "impuls", K.ip_(vremya="11:30"), impuls)[2]) == 0
    assert len(K.sdelki(gist + [K.den_i(100.0, 95.0, b=10), K.pl(100.0)], "impuls", K.ip_(vremya="11:30"), impuls)[2]) == 1
    assert len(sd_(K.den_i(100.0, 95.0, n=9), K.ip_())[2]) == 0 and len(sd_(K.den_i(100.0, 95.0, n=10), K.ip_())[2]) == 1
    propusk = K.ISTORIYA_I[:2] + [K.den_i(100.0, 100.0, n=5)] + K.ISTORIYA_I[2:] + [LONG, K.pl(100.0)]
    tr = K.sdelki(propusk, "impuls", K.ip_(), impuls)[2]
    assert tr.tolist() == itogo(1, 95.0, 96.6, 24 + 5 + 36 + 6)           # дни: 2·12 + короткий (5 баров) + 3·12 баров до D; бар B = 6-й


def test_bar_B_posledniy_bar_dnya():
    """vremya 11:40 (бар 11, последний): «закрытие t» — вход по закрытию (gross 0 при выходе по закрытию того же бара, две комиссии), «следующий бар» — сделки нет."""
    gist = [K.den_i(100.0, c, b=11) for c in (101.0, 99.0, 101.0, 99.0, 101.0)]
    d = K.den_i(100.0, 95.0, b=11)
    for e, ozh in ((0, 1), (1, 0)):
        assert len(K.sdelki(gist + [d, K.pl(100.0)], "impuls", K.ip_(vremya="11:40"), impuls, e=e)[2]) == ozh


@pytest.mark.parametrize("sila,okno,porog", [("z", 5, 1.0), ("z", 8, 1.5), ("polosa", 5, 1.0), ("polosa", 10, 0.5)])
def test_ocenki_nezavisimaya_formula(sila, okno, porog):
    """Сигнал `impuls.signal` на 90 случайных днях = формула циклами: импульсы дней с баром B, M и S (ddof = 1) по okno последним ПРОШЛЫМ определённым."""
    rng = np.random.default_rng(3)
    dni, imp = [], []
    for _ in range(90):
        o = 100.0 * np.exp(rng.normal(0, 0.01))
        p = o * np.exp(rng.normal(0, 0.01))
        dni.append(K.den_i(o, p, K.pl(p, 5)[:5], b=6))
        imp.append(np.log(p / o))
    vh = K.istochnik(dni).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    dl, kr, b = impuls.signal(vh, vn.Dni(vh), impuls.Impuls(sila, "10:50", okno, porog))
    for k in range(90):
        w = imp[max(0, k - okno):k]
        ok = len(w) == okno
        m = sum(w) / okno if ok and sila == "polosa" else 0.0
        s = K.sd(w) if ok else np.nan
        assert bool(dl[k]) == (ok and imp[k] <= m - porog * s) and bool(kr[k]) == (ok and imp[k] >= m + porog * s), k
        assert b[k] == 12 * k + 6
    assert dl.sum() >= 3 and kr.sum() >= 3
