"""K41, поля `razryv_otkr.vnutri` и `sila = polosa_10m` (10-минутные бары руками, помощник K28): известные ответы.

`vnutri`: окно 5, порог 1,5; закрытия окна (дни 1…5) [97, 101, 101, 99, 102] — SMA 100, σ (ddof = 1) ровно 2, вчерашнее закрытие 102 лежит на расстоянии ровно 1,0 σ: при vnutri = 1,0 сигнал есть (граница
включена), при 0,99 — нет; зеркально для короткой (закрытия [103, 99, 99, 101, 98] — вчерашнее 98, расстояние 2 = 1,0 σ).
`polosa_10m`: SMA и σ — по `okno` закрытиям баров до первого бара дня D (ручной расчёт циклами); бар дня D в окно не входит; окно захватывает несколько сессий; нехватка баров — сигнала нет."""
import math

import numpy as np
import pytest

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import polosa_10m, razryv_otkr, variant, vnutridnevnye as vn

DL = (100.0, 97.0, 101.0, 101.0, 99.0, 102.0)
KR = (100.0, 103.0, 99.0, 99.0, 101.0, 98.0)


def signal(dni, r, modul=razryv_otkr):
    ist = K.istochnik(dni)
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    return modul.signal(vh, vn.Dni(vh), r)


def dni_v(zakr, o):
    """Шесть дней истории (плоские, закрытия zakr) и день D = 6 с открытием o (плоский)."""
    return [K.pl(c) for c in zakr] + [K.pl(o)]


@pytest.mark.parametrize("vnutri,est", [(None, True), (1.0, True), (1.01, True), (0.99, False), (0.5, False), (0.0, False)])
def test_vnutri_dlinnaya_granica_vklyuchena(vnutri, est):
    dl, kr = signal(dni_v(DL, 95.0), razryv_otkr.RazryvOtkr("polosa", 5, 1.5, vnutri=vnutri))
    assert bool(dl[6]) is est and not kr[6]


@pytest.mark.parametrize("vnutri,est", [(None, True), (1.0, True), (0.99, False), (0.0, False)])
def test_vnutri_korotkaya_granica_vklyuchena(vnutri, est):
    dl, kr = signal(dni_v(KR, 105.0), razryv_otkr.RazryvOtkr("polosa", 5, 1.5, vnutri=vnutri))
    assert bool(kr[6]) is est and not dl[6]


def test_vnutri_ne_menyaet_dni_bez_osnovnogo_signala():
    """O внутри полосы 1,5σ — сигнала нет и при любом vnutri; контроль: без vnutri ничего не появилось."""
    for v in (None, 1.0, 10.0):
        dl, kr = signal(dni_v(DL, 99.0), razryv_otkr.RazryvOtkr("polosa", 5, 1.5, vnutri=v))
        assert not dl.any() and not kr.any()


def test_vnutri_vchera_a_ne_segodnya():
    """Вчерашнее закрытие (день 5) = 102 — на границе. Закрытие самого дня D (= O, плоский день) далеко от SMA (95), но на сигнал не влияет: проверяется именно C(D−1)."""
    dl, _ = signal(dni_v(DL, 95.0), razryv_otkr.RazryvOtkr("polosa", 5, 1.5, vnutri=1.0))
    assert dl[6]
    dl, _ = signal(dni_v(DL[:5] + (110.0,), 95.0), razryv_otkr.RazryvOtkr("polosa", 5, 1.5, vnutri=1.0))     # вчера 110 — окно другое: SMA 101,6, вчерашнее далеко
    assert not dl[6]


def s2(sila="polosa", okno=5, porog=1.5, cel=None, **kw):
    """Набор правил S2 с блоком `razryv_otkr` (sila, поля kw); S1 — прежний `z`."""
    blok = {"sila": sila, "okno": okno, "porog": porog, "cel": cel, "vyhod_vremya": None, **kw}
    return variant.iz_slovarya({"id": "t", "den": "osnovnaya", "S1": K.pravila_d("razryv_otkr", K.ro("z", 5, 1.5)), "S2": K.pravila_d("razryv_otkr", blok)}).S2


def test_vnutri_dvizhok_sdelka():
    """Через движок (`razryv_otkr.baru`): на границе — одна сделка (длинная), при 0,99 — нет."""
    for v, n in ((1.0, 1), (0.99, 0)):
        x = K.baru(K.istochnik(dni_v(DL, 95.0)), s2(vnutri=v), razryv_otkr)
        assert len(x[3][0]["AFLT"][0]) == n


def test_vnutri_oshibki_zagruzki():
    assert s2(vnutri=1.0).razryv_otkr.vnutri == 1.0 and s2(vnutri=0).razryv_otkr.vnutri == 0.0 and s2().razryv_otkr.vnutri is None
    for x in (-0.1, float("nan"), float("inf")):
        with pytest.raises(variant.VariantOshibka, match="vnutri"):
            s2(vnutri=x)
    with pytest.raises(variant.VariantOshibka, match="vnutri"):                    # у sila = polosa_razryva не определено
        s2("polosa_razryva", vnutri=1.0)


# ---- polosa_10m ---------------------------------------------------------------------------------------------------------------------------------------------------------
OKNO = [100.0, 102.0, 98.0, 101.0, 99.0]                                   # закрытия последних пяти баров дня 0: SMA 100, σ² = 2,5


def bary(zakr, o=None):
    """День из баров по закрытиям zakr (плоские бары); o — открытие первого бара (по умолчанию закрытие)."""
    b = [(c, c, c, c) for c in zakr]
    if o is not None:
        b[0] = (o,) + b[0][1:]
    return b


def dni_10(o, pervyj_zakr=None, nb=12, d0=None):
    """День 0: nb баров (первые — 200, затем последние пять — OKNO); день 1: открытие o, закрытие первого бара pervyj_zakr (по умолчанию o), остальные бары — o."""
    d0 = d0 or [200.0] * (nb - 5) + OKNO
    d1 = bary([pervyj_zakr if pervyj_zakr is not None else o] + [o] * (nb - 1), o)
    return [bary(d0), d1]


def ruchnoj(zakr, okno, nach):
    """Независимая формула: (SMA, σ ddof = 1) по `okno` закрытиям до индекса `nach` (циклы)."""
    w = zakr[nach - okno:nach]
    m = sum(w) / okno
    return m, math.sqrt(sum((x - m) ** 2 for x in w) / (okno - 1))


SMA, SD = ruchnoj(OKNO, 5, 5)


@pytest.mark.parametrize("o,dl,kr", [(95.0, True, False), (95.3, False, False), (104.7, False, False), (105.0, False, True), (100.0, False, False)])
def test_polosa_10m_porog_3_ruchnoj_raschet(o, dl, kr):
    """SMA 100, σ = √2,5 = 1,5811 (отклонения 0, 2, −2, 1, −1: сумма квадратов 10, делить на 4): нижняя граница 100 − 3σ = 95,2566, верхняя 104,7434 (строго)."""
    assert (SMA, SD) == pytest.approx((100.0, math.sqrt(2.5)), abs=1e-12)
    assert (SMA - 3 * SD, SMA + 3 * SD) == pytest.approx((95.2566, 104.7434), abs=1e-4)
    d, k = signal(dni_10(o), razryv_otkr.RazryvOtkr("polosa_10m", 5, 3.0))
    assert (bool(d[1]), bool(k[1])) == (dl, kr)
    assert not d[0] and not k[0]                                            # первый день окна не имеет


def test_polosa_10m_bar_dnya_D_v_okno_ne_vhodit():
    """Закрытие первого бара дня D — 500: если бы бар входил в окно, SMA и σ выросли бы и сигнала не было бы; на настоящем окне сигнал есть при любом закрытии бара дня D."""
    for z in (95.0, 500.0, 1.0):
        assert signal(dni_10(95.0, z), razryv_otkr.RazryvOtkr("polosa_10m", 5, 3.0))[0][1]


def test_polosa_10m_okno_zahvatyvaet_neskolko_sessij():
    """okno = 15 при 12 барах в дне: окно дня 2 — последние 3 бара дня 0 и все 12 баров дня 1; считается ручным циклом."""
    d0 = [200.0] * 7 + OKNO
    zakr = [x for x in d0] + [96.0 + 0.5 * i for i in range(12)]
    m, s = ruchnoj(zakr, 15, 24)
    o_dl, o_kr = m - 2 * s - 0.01, m + 2 * s + 0.01
    for o, dl, kr in ((o_dl, True, False), (o_kr, False, True), (m, False, False)):
        dni = [bary(d0), bary([96.0 + 0.5 * i for i in range(12)]), bary([o] * 12)]
        d, k = signal(dni, razryv_otkr.RazryvOtkr("polosa_10m", 15, 2.0))
        assert (bool(d[2]), bool(k[2])) == (dl, kr)
        assert not d[1] and not k[1]                                           # у дня 1 только 12 баров до него — окно из 15 неполно
    # контроль: порог по ближайшим 12 барам дал бы другое окно
    m12, _ = ruchnoj(zakr, 12, 24)
    assert m12 != pytest.approx(m)


@pytest.mark.parametrize("okno,est", [(12, True), (13, False), (30, False)])
def test_polosa_10m_nehvatka_barov_signala_net(okno, est):
    """До дня 1 ровно 12 баров: окно 12 — есть, 13 и больше — сигнала нет (даже при бешеном открытии)."""
    d, _ = signal(dni_10(1.0, d0=[100.0 + (i % 3) for i in range(12)]), razryv_otkr.RazryvOtkr("polosa_10m", okno, 3.0))
    assert bool(d[1]) is est


def test_polosa_10m_ploskoe_okno_signala_net():
    """Нулевой размах окна (σ = 0) — сигнала нет, как у `polosa` K28."""
    d, k = signal(dni_10(50.0, d0=[100.0] * 12), razryv_otkr.RazryvOtkr("polosa_10m", 5, 3.0))
    assert not d.any() and not k.any()


def test_polosa_10m_dvizhok_sdelka_i_cel():
    """S2 с `polosa_10m` (порог 3, цель 0,5): длинная сделка на открытии дня 1 по 95; уровень цели U = O + 0,5·(C(D−1) − O), C(D−1) — закрытие дня 0 (99)."""
    p = s2("polosa_10m", 5, 3.0, 0.5)
    dni = dni_10(95.0)
    dni[1] = bary([95.0] * 12, 95.0)
    dni[1][3] = (95.0, 97.5, 95.0, 96.0)                                         # бар 3 доходит до U = 95 + 0,5·(99 − 95) = 97
    x = K.baru(K.istochnik(dni + [K.pl(95.0)]), p, razryv_otkr, es=(0,))
    (sd,) = x[3][0]["AFLT"]
    assert len(sd) == 1 and sd[0, 0] == 12 and sd[0, 1] == 1.0
    assert sd[0, 2] == pytest.approx(math.log(97.0 / 95.0) + 0.0, abs=1e-12)     # выход по цене уровня 97 (бар 3 дня 1)


def test_polosa_10m_oshibki_zagruzki():
    def r(**kw):
        return K.pravila_d("razryv_otkr", {"sila": "polosa_10m", "okno": 39, "porog": 3.0, "cel": 0.5, "vyhod_vremya": None, **kw})

    def zagruzit(s2):
        return variant.iz_slovarya({"id": "t", "den": "osnovnaya", "S1": K.pravila_d("razryv_otkr", K.ro("z", 5, 1.5)), "S2": s2})

    assert zagruzit(r()).S2.razryv_otkr.sila == "polosa_10m"
    assert zagruzit(r(okno=195)).S2.razryv_otkr.okno == 195
    for kw in ({"maks": 5.0}, {"otnositelno_indeksa": True}, {"otn_10": True}, {"vnutri": 1.0}, {"okno": 4}):
        with pytest.raises(variant.VariantOshibka):
            zagruzit(r(**kw))
    with pytest.raises(variant.VariantOshibka, match="sila"):                      # у S1 только z
        variant.iz_slovarya({"id": "t", "den": "osnovnaya", "S1": r(), "S2": r()})
    assert polosa_10m.polosa  # модуль подключён
