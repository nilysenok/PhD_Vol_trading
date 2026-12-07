"""K30, G1–G2: `razryv_otkr.sila = polosa_razryva` (только S2) — полоса по ряду самих разрывов G(d) = ln(O(d) / C(d−1)): M и S (ddof = 1) по `okno` последним определённым G раньше D,
длинная при G(D) ≤ M − k·S, короткая при G(D) ≥ M + k·S. Оценка независимой формулой (циклы), известный ответ руками при обоих исполнениях, граница равенства, нет окна, S = 0,
день без G в окне пропускается, фильтр рынка, ошибки загрузки; мутанты «G(D) входит в своё окно», «полоса по закрытиям вместо разрывов», «S с ddof = 0», «граница строгая»."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k30 as P
from moex_volatility.kontr.pravila import razryv_otkr as ro, variant, vnutridnevnye as vn


def stsenarij(g6, c6):
    """История 0…5 (`ISTORIYA_G`), день D = 6 с разрывом g6 и закрытием c6, день 7 открывается по закрытию D (G = 0)."""
    g = list(P.ISTORIYA_G) + [g6, 0.0]
    dni, zakr, o = P.dni_po_razryvam(g, [100.0] * 6 + [c6, c6])
    return dni, o[6], c6


@pytest.mark.parametrize("e", [0, 1])
def test_dlinnaya_izvestnyj_otvet(e):
    """M = 0,01, S = 0,01 (руками), k = 2: граница −0,01; G(D) = −0,05 → длинная. Вход «закрытие t» по O = 100·e^−0,05, «открытие t+1» по середине (O + 98) / 2; выход по закрытию дня 98.
    Дни 1…5 (окно неполное) и день 7 (G = 0 внутри полосы) сделок не дают."""
    dni, o, c = stsenarij(-0.05, 98.0)
    _, x, tr = P.sdelki(dni, e=e)
    vhod = o if e == 0 else (o + c) / 2
    assert tr.tolist() == [[72.0 + e, 1.0, pytest.approx(np.log(98.0 / vhod)), 2 * K.COMM]]
    assert np.flatnonzero(x[0][e]["AFLT"]).tolist() == list(range(72 + e, 83))


@pytest.mark.parametrize("e", [0, 1])
def test_korotkaya_izvestnyj_otvet(e):
    """G(D) = +0,05 ≥ 0,01 + 2·0,01 = 0,03 → короткая; доход −ln(выход / вход); `napravleniya = dlinnye` её убирает."""
    dni, o, c = stsenarij(0.05, 102.0)
    _, _, tr = P.sdelki(dni, e=e)
    vhod = o if e == 0 else (o + c) / 2
    assert tr.tolist() == [[72.0 + e, -1.0, pytest.approx(-np.log(102.0 / vhod)), 2 * K.COMM]]
    assert len(P.sdelki(dni, e=e, napravleniya="dlinnye")[2]) == 0


def test_vnutri_polosy_signala_net():
    """G(D) = −0,005 и +0,02 лежат между −0,01 и 0,03 — сигнала нет; порог k = 1: границы 0,00 и 0,02 — тот же −0,005 вне полосы (длинная)."""
    for g6 in (-0.005, 0.02):
        dni, _, _ = stsenarij(g6, 100.0)
        assert len(P.sdelki(dni)[2]) == 0
    assert len(P.sdelki(stsenarij(-0.005, 100.0)[0], P.blok(porog=1.0))[2]) == 1


def test_granica_ravenstva_vklyuchena():
    """G = M − k·S ровно (и M + k·S) — сигнал есть; на один шаг float внутрь — нет."""
    g = np.array([np.nan, 0.02, 0.0, 0.02, 0.0, 0.01, 0.0])
    m, s = ro.polosa_razryva(g, 5)
    assert (m[6], s[6]) == pytest.approx((0.01, 0.01), rel=1e-12)
    niz, verh = m[6] - 2.0 * s[6], m[6] + 2.0 * s[6]
    dl, kr = ro.storony(np.array([niz, verh, np.nextafter(niz, 1.0), np.nextafter(verh, -1.0)]), m[6], s[6], 2.0)
    assert dl.tolist() == [True, False, False, False] and kr.tolist() == [False, True, False, False]


def test_net_okna_i_s_ravno_nulyu_signala_net():
    """В окне меньше `okno` определённых G (день D = 5: G дней 1…4 — четыре) — сигнала нет; все G окна равны (S = 0) — сигнала нет при любом G(D)."""
    dni, _, _ = P.dni_po_razryvam([0.0, 0.02, 0.0, 0.02, 0.0, -0.05])
    assert len(P.sdelki(dni)[2]) == 0
    dni, _, _ = P.dni_po_razryvam([0.0] + [0.01] * 5 + [-0.2, 0.0])
    assert len(P.sdelki(dni)[2]) == 0
    dni, _, _ = P.dni_po_razryvam([0.0] + [0.01, 0.0, 0.01, 0.0, 0.01] + [-0.2, 0.0])
    assert len(P.sdelki(dni)[2]) == 1                                         # контроль: с разбросом в окне тот же сдвиг даёт сигнал


def test_den_bez_G_propuskaetsya_v_okne():
    """G = [NaN, a, b, NaN, c, d, e, x]: окно дня 7 при okno = 5 — a, b, c, d, e (NaN пропущен, берутся последние определённые); независимая формула."""
    a, b, c, d, e, x = 0.03, -0.01, 0.02, 0.0, 0.01, -0.04
    g = np.array([np.nan, a, b, np.nan, c, d, e, x])
    m, s = ro.polosa_razryva(g, 5)
    w = [a, b, c, d, e]
    mm = sum(w) / 5
    ss = (sum((v - mm) ** 2 for v in w) / 4) ** 0.5
    assert (m[7], s[7]) == pytest.approx((mm, ss), rel=1e-12)
    assert np.isnan(s[6]) and np.isnan(m[5])                    # на дне 6 определённых G до него четыре (a, b, c, d) — нет окна
    assert P.signal_ruchnoj(g, 7, 5, 1.0) == (1 if x <= mm - ss else 0) == 1


@pytest.mark.parametrize("okno,porog", [(5, 1.0), (8, 1.0), (12, 0.5), (20, 1.5)])
def test_ocenka_nezavisimaya_formula(okno, porog):
    """Сигнал `razryv_otkr.signal` на 120 случайных днях = формула циклами (окно — последние определённые G раньше D, G(D) не входит)."""
    dni, _, _, g = P.sluchajnye_dni(5, 120)
    vh = K.istochnik(dni).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    dl, kr = ro.signal(vh, vn.Dni(vh), ro.RazryvOtkr("polosa_razryva", okno, porog))
    ozh = [P.signal_ruchnoj(g, k, okno, porog) for k in range(len(g))]
    assert dl.tolist() == [s == 1 for s in ozh] and kr.tolist() == [s == -1 for s in ozh]
    assert sum(abs(s) for s in ozh) >= 3


def test_mutanty_lovyatsya():
    """Каждый мутант меняет сигнал случайного ряда (и известный ответ): G(D) в своём окне; полоса по закрытиям вместо разрывов; ddof = 0; граница строгая (тест границы)."""
    dni, _, _, g = P.sluchajnye_dni(5, 200)
    vh = K.istochnik(dni).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    r = ro.RazryvOtkr("polosa_razryva", 8, 1.5)
    ver = [x.tolist() for x in ro.signal(vh, vn.Dni(vh), r)]
    assert sum(map(sum, ver)) >= 3
    for staroe, novoe in (("np.searchsorted(idx, np.arange(len(g)))", "np.searchsorted(idx, np.arange(len(g)), side=\"right\")"),
                          ("polosa_razryva(g, r.okno)", "polosa_razryva(np.log(d.cl), r.okno)"),
                          ("ddof=1))", "ddof=0))")):
        mut = K.mut(ro, staroe, novoe)
        assert [x.tolist() for x in mut.signal(vh, vn.Dni(vh), r)] != ver, novoe
    strogo = K.mut(ro, "g <= m - porog * s", "g < m - porog * s")
    niz = 0.01 - 2.0 * 0.01
    assert not strogo.storony(np.array([niz]), 0.01, 0.01, 2.0)[0][0] and ro.storony(np.array([niz]), 0.01, 0.01, 2.0)[0][0]


def test_mutanty_lomayut_izvestnyj_otvet():
    """Сценарий руками у границы: k = 2,9, M = 0,01, S = 0,01 → граница −0,019. G(D) = −0,017 внутри полосы (сигнала нет); у мутанта «ddof = 0» S = 0,01·√(4/5) = 0,00894,
    граница −0,0159 — сигнал появляется; G(D) = −0,021 — сигнал есть у обоих."""
    b = P.blok(porog=2.9)
    chislo = lambda modul, g6: len(P.sdelki(stsenarij(g6, 100.0)[0], b, modul=modul)[2])
    ddof0 = K.mut(ro, "ddof=1))", "ddof=0))")
    assert (chislo(ro, -0.017), chislo(ddof0, -0.017)) == (0, 1)
    assert (chislo(ro, -0.021), chislo(ddof0, -0.021)) == (1, 1)


def test_oba_ispolneniya_i_rynok_i_dividendy():
    """Фильтр рынка («выше средней 3 дней») действует на обе стороны: растущий индекс — сделка есть, падающий — нет; с дивидендами (выплата в истории) сделка та же."""
    dni, o, c = stsenarij(-0.05, 98.0)
    rynok = {"rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 3}}
    vverh, vniz = K.indeks_df(8), K.indeks_df(8, [1000.0 - 10.0 * i for i in range(8)])
    for e in (0, 1):
        assert len(P.sdelki(dni, e=e, ind=vverh, **rynok)[2]) == 1
        assert len(P.sdelki(dni, e=e, ind=vniz, **rynok)[2]) == 0
        _, _, tr = P.sdelki(dni, e=e, div=True, sob=K.vyplaty((3, 1.0)))
        assert len(tr) == 1 and tr[0][0] == 72 + e


def test_oshibki_zagruzki_sily():
    """`polosa_razryva` у S1 — ошибка; у S2 допустимы `polosa` и `polosa_razryva`, `z` у S2 — ошибка; неизвестное значение — ошибка; хэш `polosa` ≠ хэшу `polosa_razryva`."""
    z, pr, pl = P.blok(sila="z"), P.blok(), P.blok(sila="polosa")
    d = lambda s1, s2: {"id": "n", "S1": K.pravila_d("razryv_otkr", s1), "S2": K.pravila_d("razryv_otkr", s2), "den": "osnovnaya"}
    with pytest.raises(variant.VariantOshibka):
        variant.iz_slovarya(d(pr, pr))
    with pytest.raises(variant.VariantOshibka):
        variant.iz_slovarya(d(pr, z))
    with pytest.raises(variant.VariantOshibka):
        variant.iz_slovarya(d(z, P.blok(sila="x")))
    a, b = variant.iz_slovarya(d(z, pr)), variant.iz_slovarya(d(z, pl))
    assert a.S2.razryv_otkr.sila == "polosa_razryva" and variant.hesh(a) != variant.hesh(b)
