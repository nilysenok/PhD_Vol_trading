"""K51: `razryv_otkr.mediana_maks` k — сделки дня D разрешены, только если |m(D)| ≤ k; m — медиана g / σ по всем бумагам с открытием в день D и определённой σ (g = ln(O / C(D−1)), σ — 20 дней до D).
17 бумаг, история `HIST20`: бумага с z = −3 открывается так, что g / σ = −3 (σ20 = `T49.SIGMA20`); без разрыва — z = 0. Известные ответы: медиана 0, −3, −1,5."""
import numpy as np
import pytest

import kontr_pr_k51 as T
from moex_volatility.kontr.pravila import mediana_razryva as mr

BUMAGI = T.BUMAGI
VOSEM = {t: -3.0 for t in BUMAGI[:8]}                       # 8 бумаг с разрывом вниз на 3σ (длинные сигналы), остальные 9 — без разрыва


def sd(k, z=VOSEM, **dni_kw):
    return set(T.sd17(T.dni17(z, **dni_kw), T.pravila(mediana_maks=k)))


def mediana(z=VOSEM, **dni_kw):
    ist = T.istochnik(T.dni17(z, **dni_kw))
    sutki, m = mr.tablica(ist, T.pravila(mediana_maks=1.0), False, "osnovnaya")
    return float(m[-1]), m


def test_mediana_nulevaya_sdelki_idut_mediana_minus_tri_net():
    assert sd(1.0) == set(BUMAGI[:8]) and mediana()[0] == pytest.approx(0.0, abs=1e-9)                         # 8 × (−3) и 9 × 0: медиана 0
    devyat = {t: -3.0 for t in BUMAGI[:9]}
    assert sd(1.0, devyat) == set() and mediana(devyat)[0] == pytest.approx(-3.0, abs=1e-9)                    # 9 × (−3): медиана −3, |m| = 3 > 1
    assert sd(3.5, devyat) == set(BUMAGI[:9])


def test_znak_mediany_ne_vazhen_modul():
    vverh = {t: 3.0 for t in BUMAGI[:9]}                                                                       # разрыв вверх: m = +3
    assert mediana(vverh)[0] == pytest.approx(3.0, abs=1e-9) and sd(1.0, vverh) == set() and sd(3.5, vverh) == set(BUMAGI[:9])


def test_bumaga_bez_dnya_d_ne_vhodit_v_mediany():
    assert mediana(bez_d=("SBER",))[0] == pytest.approx(-1.5, abs=1e-9)                                         # 16 значений: 8 × (−3), 8 × 0 → −1,5
    assert sd(1.0, bez_d=("SBER",)) == set() and sd(1.6, bez_d=("SBER",)) == set(BUMAGI[:8])


def test_bumaga_s_neopredelennoj_sigma_ne_vhodit_v_mediany():
    assert mediana(ploskie=("SBER",))[0] == pytest.approx(-1.5, abs=1e-9)                                       # плоская история: σ = 0 — значение не определено, а не 0
    assert sd(1.0, ploskie=("SBER",)) == set()


def test_granica_vklyuchena():
    m = abs(mediana(bez_d=("SBER",))[0])
    assert sd(m, bez_d=("SBER",)) == set(BUMAGI[:8]) and sd(float(np.nextafter(m, 0.0)), bez_d=("SBER",)) == set()


def test_mediana_ne_opredelena_sdelok_net():
    dni = T.dni17(VOSEM)
    for t in dni:
        dni[t] = dni[t][:3] + dni[t][-1:]                                                                        # три дня истории — окна σ нет ни у одной бумаги
    p = T.pravila(mediana_maks=100.0)
    assert np.isnan(mr.tablica(T.istochnik(dni), p, False, "osnovnaya")[1]).all()
    assert T.sd17(dni, p) == {}                                                                              # m не определена — сделок нет (сигнала без σ нет и так: контроль — прямой допуск)
    vh = T.istochnik(dni).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    assert not mr.maska(T.istochnik(dni), vh, p, False, "osnovnaya").any()


def test_otbor_posle_maks_signalov():
    shest = {t: -3.0 for t in BUMAGI[:6]}
    assert set(T.sd17(T.dni17(shest), T.pravila(maks_signalov=5, mediana_maks=1.0))) == set()                  # 6 сигналов > 5
    assert set(T.sd17(T.dni17(shest), T.pravila(maks_signalov=6, mediana_maks=1.0))) == set(BUMAGI[:6])


def test_pervyj_bar_tolko_cena_otkrytiya():
    """Закрытие первого бара дня D в g не входит: закрытие 101 (без разрыва) при открытии с разрывом −3σ — m всё равно −3."""
    devyat = {t: -3.0 for t in BUMAGI[:9]}
    assert mediana(devyat, pervyj={t: 101.0 for t in BUMAGI})[0] == pytest.approx(-3.0, abs=1e-9)
