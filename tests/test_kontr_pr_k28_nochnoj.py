"""K28, G1: блок `nochnoj` — оценки `z` и `polosa` независимой формулой, сигнал, известный ответ руками при обоих исполнениях, нет окна / σ = 0 / короткий день, мутанты
«сигнал при следующем баре видит последний бар дня», «в окно σ входит день D». Синтетика — `kontr_pr_k28.nochnoj_dni` (история 100, 101, 100, 101, 100, 101; день D = 6 падает к 94, день D′ = 7 открывается 96)."""
import numpy as np
import pytest

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import nochnoj, vnutridnevnye as vn

GROSS = np.log(96.0 / 94.0)


def schet(dni, blok=None, sid="S1", modul=nochnoj, **kw):
    ist = K.istochnik(dni)
    p = K.pravila("nochnoj", blok or K.nj(), sid, **kw)
    return ist, K.baru(ist, p, modul)


@pytest.mark.parametrize("sid", ["S1", "S2"])
def test_izvestnyj_otvet_oba_ispolneniya(sid):
    """Падение к 94 (z ≈ −6,6; полоса — ниже SMA − 1,5σ): покупка по закрытию 94 (бар 83), выход по открытию 96 (бар 84); net D = −комиссия, net D′ = ln(96/94) − комиссия."""
    ist, x = schet(K.nochnoj_dni(95.0), sid=sid)
    for e in (0, 1):
        assert x[3][e]["AFLT"][0].tolist() == [[83.0, 1.0, pytest.approx(GROSS), 2 * K.COMM]]
        net = K.dnevnoj(ist, x, e)
        assert net["2015-01-13"] == pytest.approx(-K.COMM) and net["2015-01-14"] == pytest.approx(GROSS - K.COMM)
        assert sum(abs(v) for d, v in net.items() if d not in ("2015-01-13", "2015-01-14")) == 0.0
        assert [i for i in np.flatnonzero(x[0][e]["AFLT"])] == [83] and x[0][e]["AFLT"][83] == 1.0      # позиция конца бара L(D); ночь в барах не видна
        assert [i for i in np.flatnonzero(x[2][e]["AFLT"])] == [83, 84]                                  # комиссия: вход на L(D), выход на F(D′)


def test_sled_bar_ne_vidit_poslednego_bara_dnya():
    """Бар 10 закрывается в 100,5, бар 11 — в 94: при «закрытии t» (P = 94) сигнал есть, при «открытии t+1» (P = 100,5, последний бар не виден) — нет; вход, если есть, по 94."""
    for sid in ("S1", "S2"):
        _, x = schet(K.nochnoj_dni(100.5), sid=sid)
        assert len(x[3][0]["AFLT"][0]) == 1 and len(x[3][1]["AFLT"][0]) == 0


def zakr_i_p(rng, dney=50, nb=12):
    zakr = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.015, dney)))
    p1 = zakr * np.exp(rng.normal(0, 0.01, dney))
    dni = []
    for c, q in zip(zakr, p1):
        b = [(c, c, c, c)] * nb
        b[nb - 2] = (c, max(c, q), min(c, q), q)
        dni.append(b)
    return zakr, p1, dni


@pytest.mark.parametrize("sila,okno,porog", [("z", 5, 1.0), ("z", 8, 1.0), ("z", 12, 0.5), ("polosa", 5, 1.0), ("polosa", 8, 1.5), ("polosa", 12, 0.5)])
def test_ocenki_nezavisimaya_formula(sila, okno, porog):
    """Сигнал `nochnoj.signal` на 50 случайных днях = формула циклами (σ ddof = 1 по `okno` доходностям; SMA и σ_C по `okno` − 1 закрытию и цене решения), оба исполнения."""
    zakr, p1, dni = zakr_i_p(np.random.default_rng(3), dney=120)
    ist = K.istochnik(dni)
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    d = vn.Dni(vh)
    r = nochnoj.Nochnoj(sila, okno, porog)
    for e, cena in ((0, zakr), (1, p1)):
        sig = nochnoj.signal(vh, d, r, e)
        ozh = [K.signal_ruchnoj(zakr, k, okno, porog, sila, cena[k]) == 1 for k in range(len(zakr))]
        assert sig.tolist() == ozh
        assert 1 <= sum(ozh) < 60          # контроль: сигналы есть, но не везде


def test_net_okna_sigma_nul_korotkij_den():
    """Нет окна (D = 5 при okno = 5: нужно 6 закрытий) — нет сигнала; плоская история (σ = 0 / σ_C = 0) — нет сигнала, а без охраны было бы z = −∞ и P ≤ SMA; день из 9 баров — нет, из 10 — есть."""
    dni = K.nochnoj_dni(95.0)
    _, x = schet(dni[:5] + [dni[6]] + dni[7:])             # D на пятом дне ряда (пять закрытий до него, нужно шесть)
    assert len(x[3][0]["AFLT"][0]) == 0
    ploskie = [K.pl(100.0)] * 6 + [K.pl(100.0, 11) + [(100.0, 100.0, 94.0, 94.0)]] + [K.nochnoj_dni()[7]]
    assert len(schet(ploskie)[1][3][0]["AFLT"][0]) == 0                # S1: σ = 0 (S2 с падением сигнал даёт: σ_C > 0 из-за P)
    p100 = [K.pl(100.0)] * 6 + [K.pl(100.0, 11) + [(100.0, 100.0, 100.0, 100.0)]] + [K.nochnoj_dni()[7]]
    assert 83.0 not in schet(p100, sid="S2")[1][3][0]["AFLT"][0][:, 0]       # σ_C = 0: P равна SMA, но σ_C = 0 — сигнала нет (на следующем дне оценка есть — это другая сделка)
    korotkij = lambda n: K.nochnoj_dni(95.0)[:6] + [K.pl(101.0, n - 2) + [(101.0, 101.0, 95.0, 95.0), (95.0, 96.0, 93.5, 94.0)]] + [K.nochnoj_dni()[7]]
    assert len(schet(korotkij(9))[1][3][0]["AFLT"][0]) == 0 and len(schet(korotkij(10))[1][3][0]["AFLT"][0]) == 1


def test_mutant_posledniy_bar_viden_pri_sleduyushchem_bare():
    """Мутант «сигнал при следующем баре видит последний бар дня» (P = закрытие L(D) при обоих исполнениях): на сценарии с баром 10 = 100,5 даёт вход при e = 1 — тест ловит."""
    mut = K.mut(nochnoj, "vh.c[d.kon - 1]", "vh.c[d.kon]")
    chisto = schet(K.nochnoj_dni(100.5))[1][3][1]["AFLT"][0]
    gryaz = schet(K.nochnoj_dni(100.5), modul=mut)[1][3][1]["AFLT"][0]
    assert len(chisto) == 0 and len(gryaz) == 1


def test_mutant_v_okno_sigma_vhodit_den_d(monkeypatch):
    """Мутант «в окно σ входит день D»: σ с доходностью дня D больше, z слабее порога 3 — сигнал пропадает; настоящий код сигнал даёт."""
    mv = K.mut(vn, "out[m:] = sliding_window_view(x, m)[:len(x) - m]", "out[m - 1:] = sliding_window_view(x, m)")
    ist = K.istochnik(K.nochnoj_dni(95.0))
    p = K.pravila("nochnoj", K.nj(porog=3.0))
    assert len(K.baru(ist, p, nochnoj)[3][0]["AFLT"][0]) == 1
    monkeypatch.setattr(nochnoj, "vn", mv)
    assert len(K.baru(ist, p, nochnoj)[3][0]["AFLT"][0]) == 0
