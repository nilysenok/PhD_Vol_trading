"""K47, честность: порча баров после момента решения и будущих дней не меняет отбор (`pereryv`, `bez_otsechki`, `napravleniya`) и сигнал; у `limit` бары после исполнения не меняют факт и цену входа
(выход, понятно, меняется); контроли значимости — порча до момента решения (или самого бара исполнения) результат меняет."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k47 as T
from moex_volatility.kontr.pravila import kalendar as kl, vnutridnevnye as vn

TOUCH0 = (95.0, 95.5, 93.0, 94.0)
TOUCH2 = (94.2, 94.3, 93.0, 93.2)
LIM = {"dolya": 0.25, "srok": None}


def sluchajnyj_bar(rng, bazovaya=95.0):
    o = bazovaya + rng.uniform(-6, 6)
    c = o + rng.uniform(-3, 3)
    return (o, max(o, c) + rng.uniform(0, 2), min(o, c) - rng.uniform(0, 2), c)


def isporchen(den, rng, s):
    """Копия дня с бара s: случайные бары."""
    return [b if i < s else sluchajnyj_bar(rng) for i, b in enumerate(den)]


def vhod(dni, e, **kw):
    s = [x for x in T.sdelki(K.istochnik(dni), T.pravila(limit=LIM, **kw), e) if T.D0 <= x[0] < T.D0 + 12]      # сделки дня D (будущие дни — свои сделки)
    return [x[:2] for x in s], len(s)


@pytest.mark.parametrize("zerno", range(10))
@pytest.mark.parametrize("e,den,b", [(0, T.dl(b0=TOUCH0), 0), (1, T.dl(b0=TOUCH0, b2=TOUCH2), 2)])
def test_limit_bary_posle_ispolneniya_ne_menyayut_fakt_i_cenu_vhoda(zerno, e, den, b):
    rng = np.random.default_rng(zerno)
    osn = vhod(T.T42.dni(den), e)
    assert osn[1] == 1 and osn[0][0][0] == T.D0 + b
    isp = vhod(T.T42.dni(isporchen(den, rng, b + 1)), e)
    assert isp[0][:1] == osn[0][:1] and isp[0][0][1] == pytest.approx(osn[0][0][1])


@pytest.mark.parametrize("zerno", range(6))
def test_limit_budushchie_dni_ne_menyayut_vhod(zerno):
    rng = np.random.default_rng(100 + zerno)
    den = T.dl(b0=TOUCH0)
    budushchie = [[sluchajnyj_bar(rng, 100.0) for _ in range(12)] for _ in range(3)]
    for e in (0, 1):
        a = vhod(T.T42.dni(den), e)
        b = vhod(T.T42.dni(den) + budushchie, e)
        assert b == a


def test_limit_kontrol_znachimosti_porcha_do_ispolneniya_menyaet():
    den = T.dl(b0=TOUCH0)
    assert vhod(T.T42.dni(den), 0)[1] == 1
    assert vhod(T.T42.dni(T.dl()), 0)[1] == 0                                       # бар исполнения испорчен — заявка не исполнилась
    r = vhod(T.T42.dni(T.dl(b0=(95.0, 95.5, 94.5, 95.2), b1=(95.2, 95.4, 92.5, 93.0))), 0)
    assert r[0][0][0] == T.D0 + 1                                                    # касание в баре 1 — вход в баре 1, не в баре 0


@pytest.mark.parametrize("zerno", range(8))
def test_kalendar_otbor_dnya_ne_zavisit_ot_bar_posle_otkrytiya_i_budushchih_dnej(zerno):
    rng = np.random.default_rng(200 + zerno)
    den = T.dl(b0=TOUCH0)
    budushchie = [[sluchajnyj_bar(rng, 100.0) for _ in range(12)] for _ in range(4)]

    def maski(dni, datas=None):
        s = T.ist_datami(dni, datas)
        vh = T.ryad(s)
        d = vn.Dni(vh)
        from moex_volatility.kontr.pravila import razryv_otkr
        return [kl.maska(vh, d, razryv_otkr.RazryvOtkr(pereryv=p, bez_otsechki=None))[6] for p in ("bez", "tolko")]

    osn = maski(T.T42.dni(den))
    assert maski(T.T42.dni(isporchen(den, rng, 1))) == osn and maski(T.T42.dni(den) + budushchie) == osn
    assert maski(T.T42.dni(den), list(K.daty(7))) == osn


@pytest.mark.parametrize("zerno", range(6))
def test_otsechka_ne_zavisit_ot_bar_posle_otkrytiya_i_budushchih_dnej(zerno):
    rng = np.random.default_rng(300 + zerno)
    den = T.dl()
    budushchie = [[sluchajnyj_bar(rng, 100.0) for _ in range(12)] for _ in range(3)]
    sob = K.vyplaty((5, 1.0))
    p = T.pravila(bez_otsechki=True, var_kw={"dividendy": True})

    def torguet(dni):
        return any(T.D0 <= x[0] < T.D0 + 12 for x in T.sdelki(T.ist_datami(dni, sob=sob), p, 0, div=True))

    assert torguet(T.T42.dni(den)) is False
    assert torguet(T.T42.dni(isporchen(den, rng, 1))) is False and torguet(T.T42.dni(den) + budushchie) is False
    assert bool(T.sdelki(T.ist_datami(T.T42.dni(den), sob=K.vyplaty((4, 1.0))), p, 0, div=True)) is True      # контроль: отсечка днём раньше — сделка есть


@pytest.mark.parametrize("zerno", range(6))
def test_napravleniya_signal_ne_zavisit_ot_bar_posle_otkrytiya(zerno):
    rng = np.random.default_rng(400 + zerno)
    for napr, den, ozhid in (("korotkie", T.kr(), True), ("korotkie", T.dl(), False), ("dlinnye", T.dl(), True)):
        bad = [den[0]] + [sluchajnyj_bar(rng, 100.0) for _ in range(11)]
        s = T.sdelki(K.istochnik(T.T42.dni(bad)), T.pravila(napr=napr), 0)
        assert bool(s) is ozhid
