"""K55: `razryv_otkr.rynok_bar1` (`protiv` | `po` | `otn_protiv`) — r1 = закрытие первого бара / открытие − 1; M1 — медиана r1 по остальным бумагам с первым баром в день D (без самой; меньше пяти — сделки нет);
s = знак разрыва; protiv: s·M1 < 0; po: s·M1 > 0; otn_protiv: s·(r1 − M1) < 0 (строго). 17 бумаг, у AFLT разрыв вниз на 3σ (длинная, s = −1), остальные без разрыва."""
import random

import pytest

import kontr_pr_k55 as H
from moex_volatility.kontr.pravila import rynok_bar1

T = H.T
BUMAGI = H.BUMAGI
DRUGIE = [t for t in BUMAGI if t != "AFLT"]
LONG = {"AFLT": -3.0}


def p(vid, **kw):
    return T.pravila(rynok_bar1=vid, **kw)


def torg(vid, z=LONG, r1=None, r2=None, e=0, dni=None, **kw):
    return H.storony(dni or H.dni17r(z, r1, r2), p(vid, **kw), e)


def rynok(r):
    """r1 всех остальных бумаг = r."""
    return {t: r for t in DRUGIE}


@pytest.mark.parametrize("e", [0, 1])
def test_protiv_i_po_rynok_po_znaku(e):
    """Разрыв вниз: рынок растёт — против разрыва (protiv — сделка), падает — по разрыву (po — сделка)."""
    vverh, vniz = rynok(0.003), rynok(-0.003)
    assert torg("protiv", r1=vverh, e=e) == {"AFLT": 1.0} and torg("protiv", r1=vniz, e=e) == {}
    assert torg("po", r1=vniz, e=e) == {"AFLT": 1.0} and torg("po", r1=vverh, e=e) == {}


def test_razryv_vverh_znaki_zerkalny():
    korot = {"AFLT": 3.0}
    assert torg("protiv", korot, rynok(-0.003)) == {"AFLT": -1.0} and torg("protiv", korot, rynok(0.003)) == {}
    assert torg("po", korot, rynok(0.003)) == {"AFLT": -1.0} and torg("po", korot, rynok(-0.003)) == {}


@pytest.mark.parametrize("vid", ["protiv", "po"])
def test_mediana_nulevaya_sdelki_net(vid):
    assert torg(vid, r1=rynok(0.0)) == {}                                                             # M1 = 0: ни против, ни по


def test_otn_protiv_bumaga_otstaet_ot_rynka():
    """Длинная (s = −1): сделка, если r1 бумаги > M1 (бумага в первом баре растёт сильнее рынка — отстаёт от падения вниз-разрыва, возврат уже идёт)."""
    r1 = lambda x: {**rynok(0.001), "AFLT": x}
    assert torg("otn_protiv", r1=r1(0.003)) == {"AFLT": 1.0}
    assert torg("otn_protiv", r1=r1(-0.003)) == {}
    assert torg("otn_protiv", r1=r1(0.001)) == {}                                                     # равенство — сделки нет (строго)


def test_mediana_bez_samoj_bumagi():
    """8 остальных бумаг при +0,1 %, 8 при +0,2 %: M1 = 0,15 %; у AFLT r1 = 0,16 % > M1 — сделка. С самой бумагой в медиане M1 = r1 (17-й элемент по середине) — разность 0, сделки не было бы."""
    r1 = {t: (0.001 if i < 8 else 0.002) for i, t in enumerate(DRUGIE)}
    r1["AFLT"] = 0.0016
    assert torg("otn_protiv", r1=r1) == {"AFLT": 1.0}


def test_tolko_pervyj_bar():
    """Первый бар остальных +0,1 % (рынок против разрыва), закрытие второго бара −0,5 %: M1 по первому бару положительна — сделка есть (по двум барам было бы нет)."""
    r1, r2 = rynok(0.001), {**rynok(-0.005), "AFLT": 0.001}
    assert torg("protiv", r1=r1, r2=r2) == {"AFLT": 1.0} and torg("po", r1=r1, r2=r2) == {}


@pytest.mark.parametrize("skolko,est", [(6, True), (5, False), (4, False)])
def test_menshe_pyati_bumag_sdelki_net(skolko, est):
    """Бумага + `skolko − 1` остальных: остальных меньше пяти — M1 не определена, сделки нет (при четырёх и при пяти бумагах всего)."""
    dni = H.dni17r(LONG, {t: 0.003 for t in DRUGIE})
    dni = {t: dni[t] for t in BUMAGI[:skolko]}
    assert ("AFLT" in H.storony(dni, p("protiv"))) is est


def test_bumaga_bez_dnya_d_ne_vhodit_v_mediany():
    """Из остальных пяти бумаг (всего 6) у одной нет дня D — остальных с первым баром четыре, M1 не определена."""
    dni = {t: H.dni17r(LONG, {t: 0.003 for t in DRUGIE}, bez_d=(BUMAGI[5],))[t] for t in BUMAGI[:6]}
    assert H.storony(dni, p("protiv")) == {}
    dni6 = {t: H.dni17r(LONG, {t: 0.003 for t in DRUGIE})[t] for t in BUMAGI[:6]}
    assert H.storony(dni6, p("protiv")) == {"AFLT": 1.0}


def test_otbor_posle_maks_signalov():
    """Сигналы у шести бумаг; maks_signalov 5 — сделок нет вообще; 6 — отбор `otn_protiv` оставляет четыре (у двух r1 ниже рынка). Без поля — все шесть."""
    z = {t: -3.0 for t in BUMAGI[:6]}
    r1 = {BUMAGI[0]: -0.003, BUMAGI[1]: -0.003, **{t: 0.003 for t in BUMAGI[2:6]}}
    assert torg("otn_protiv", z, r1, maks_signalov=5) == {}
    assert set(torg("otn_protiv", z, r1, maks_signalov=6)) == set(BUMAGI[2:6])
    assert set(H.storony(H.dni17r(z, r1), T.pravila(maks_signalov=6))) == set(BUMAGI[:6])


@pytest.mark.parametrize("vid", ["protiv", "po", "otn_protiv"])
@pytest.mark.parametrize("seed", range(20))
def test_perebor_sluchajnyh_dnej_sovpadaet_s_oraculom(vid, seed):
    """Случайные r1 всех бумаг, сигналы у шести бумаг со случайной стороной; ответ — независимый цикл со `statistics.median`."""
    rnd = random.Random(1000 * seed + len(vid))
    r1 = {t: round(rnd.uniform(-0.005, 0.005), 6) for t in BUMAGI}
    z = {t: rnd.choice((-3.0, 3.0)) for t in rnd.sample(BUMAGI, 6)}
    assert torg(vid, z, r1) == H.oracul_rynok(vid, z, r1)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("vid", ["protiv", "otn_protiv"])
def test_chestnost_porcha_posle_pervogo_bara(vid, e, seed):
    """Порча баров дня D после решения (у всех бумаг: с бара 1 при e = 0, с бара 2 при e = 1) и следующих дней не меняет отбор; контроль — закрытие первого бара меняет."""
    z = {t: -3.0 for t in BUMAGI[:4]}
    r1 = {t: (0.004 if t in z else 0.003) for t in BUMAGI}                                            # рынок +0,3 % (против разрыва вниз), у четырёх бумаг с сигналом +0,4 % (выше рынка)
    dni = H.dni17r(z, r1)
    ref = torg(vid, z, dni=dni, e=e)
    assert ref and torg(vid, z, dni=H.porcha17(dni, 1 + e, seed), e=e) == ref
    kontrol = H.dni17r(z, {t: -x for t, x in r1.items()})
    assert torg(vid, z, dni=kontrol, e=e) != ref


def test_oshibki_i_null():
    assert T.pravila().razryv_otkr.rynok_bar1 is None and rynok_bar1.VIDY == ("protiv", "po", "otn_protiv")
