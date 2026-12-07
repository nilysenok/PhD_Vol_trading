"""K37, поле `vhod_limit` (дневной автомат): известные ответы ручным счётом на обоих путях (быстрый numba и медленный Python) — касание заявки (цена заявки), открытие за заявкой (цена открытия),
заявка не коснулась за `dnej` баров (сделки нет; граница t + `dnej` включена), счёт `max_bar` с бара исполнения, на баре исполнения выход не проверяется, пока заявка стоит новых нет, обе стороны,
оба исполнения; быстрый путь равен медленному побайтно на случайных данных. Вектор параметров: 11 прежних чисел + x, dnej (индексы 11, 12)."""
import math

import numpy as np
import pytest

from test_kontr_pr_avtomat import COMM, bystro, medlenno, par as par11, sc, sluchajnyj, sluchajnye_parametry

LOG = math.log
ISPOLNENIYA = [bystro, medlenno]


def par(x=0.5, dnej=1, **kw):
    return np.r_[par11(**kw), [x, float(dnej)]]


def bary(n, izm):
    """Сценарий: цена 100, ATR 2, сигнал на закрытии бара 1 (длинная); izm — {номер бара: (open, high, low, close)}."""
    C = np.full(n, 100.0)
    O, H, L = C.copy(), C.copy(), C.copy()
    for i, (o, h, l, c) in izm.items():
        O[i], H[i], L[i], C[i] = o, h, l, c
    return O, H, L, C


def scen(izm, sig=None, n=10, **kw):
    O, H, L, C = bary(n, izm)
    return sc(n, C=C, O=O, H=H, L=L, sig=sig or {1: 1}, **kw)


def pust(r):
    return len(r[3]) == 0


@pytest.mark.parametrize("f", ISPOLNENIYA)
def test_kasanie_cena_zayavki_i_schet_max_bar_s_bara_ispolneniya(f):
    """Сигнал на баре 1, Z = 100 − 0,5·2 = 99; бар 2 касается (low 98,5), открытие 100 > Z — цена исполнения Z. Выход по времени max_bar = 2: закрытие бара 2 + 2 = 4."""
    s = scen({2: (100.0, 100.0, 98.5, 99.5), 3: (99.5, 100.5, 99.4, 100.2), 4: (100.2, 100.6, 100.1, 100.5)})
    r = f(s, 0, 10, par(0.5, 1, maxh=2))
    assert r[3].tolist() == [[2.0, 1.0, pytest.approx(LOG(100.5 / 99.0), abs=1e-14), pytest.approx(2 * COMM)]]
    assert r[0][2:4].tolist() == [1.0, 1.0] and r[0][4] == 0.0 and r[0][1] == 0.0                # позиция с конца бара 2 до закрытия бара 4
    assert r[1][2] == pytest.approx(LOG(99.5 / 99.0)) and r[1][1] == 0.0                         # доход бара исполнения — от цены заявки
    assert r[2][2] == COMM and r[2][4] == COMM and r[2][3] == 0.0                                # комиссия: вход на баре исполнения, выход на баре 4


@pytest.mark.parametrize("f", ISPOLNENIYA)
def test_otkrytie_za_zayavkoj_cena_otkrytiya(f):
    s = scen({2: (98.0, 98.5, 97.5, 98.4), 3: (98.4, 99.0, 98.0, 98.8)})
    r = f(s, 0, 10, par(0.5, 1, maxh=1))
    assert r[3][0, 0] == 2.0 and r[3][0, 2] == pytest.approx(LOG(98.8 / 98.0), abs=1e-14)       # открытие 98 ниже заявки 99 — вход по 98; выход по времени — бар 3
    assert r[1][2] == pytest.approx(LOG(98.4 / 98.0))


@pytest.mark.parametrize("f", ISPOLNENIYA)
def test_ne_kosnulas_za_dnej_net_sdeli_granica_vklyuchena(f):
    izm = {2: (100.0, 100.5, 99.5, 100.0), 3: (100.0, 100.5, 99.2, 100.0), 4: (100.0, 100.0, 98.9, 99.0)}        # low 99,5; 99,2; 98,9 — заявка 99 касается только на баре 4
    assert pust(f(scen(izm), 0, 10, par(0.5, 2, maxh=1)))                                         # dnej = 2: бары 2, 3 — не коснулась, снята
    r = f(scen(izm), 0, 10, par(0.5, 3, maxh=1))                                                    # dnej = 3: бар 4 = t + dnej включён
    assert r[3][0, 0] == 4.0 and r[3][0, 1] == 1.0
    assert pust(f(scen(izm), 0, 10, par(0.5, 1, maxh=1)))
    assert pust(f(scen({2: (100.0, 100.0, 99.0001, 100.0)}), 0, 10, par(0.5, 1, maxh=1)))         # low чуть выше Z — не касание; low = Z касается:
    assert f(scen({2: (100.0, 100.0, 99.0, 100.0)}), 0, 10, par(0.5, 1, maxh=1))[3][0, 0] == 2.0


@pytest.mark.parametrize("f", ISPOLNENIYA)
def test_korotkaya_zayavka_zerkalno(f):
    """Короткая: Z = 100 + 0,5·2 = 101; касание high ≥ Z — цена Z; открытие выше Z — по открытию."""
    r = f(scen({2: (100.0, 101.5, 100.0, 100.5), 3: (100.5, 100.6, 99.5, 99.8)}, sig={1: -1}), 0, 10, par(0.5, 1, maxh=1))
    assert r[3][0, :2].tolist() == [2.0, -1.0] and r[3][0, 2] == pytest.approx(-LOG(100.5 / 101.0) - LOG(99.8 / 100.5), abs=1e-14)
    r = f(scen({2: (102.0, 102.5, 101.5, 101.8), 3: (101.8, 101.9, 101.0, 101.2)}, sig={1: -1}), 0, 10, par(0.5, 1, maxh=1))
    assert r[3][0, 2] == pytest.approx(-LOG(101.8 / 102.0) - LOG(101.2 / 101.8), abs=1e-14)
    assert pust(f(scen({2: (100.0, 100.9, 100.0, 100.0)}, sig={1: -1}), 0, 10, par(0.5, 1, maxh=1)))


@pytest.mark.parametrize("f", ISPOLNENIYA)
def test_na_bare_ispolneniya_vyhod_ne_proveryaetsya(f):
    """Стоп 1·ATR = 2 ниже цены исполнения 99 (97) и выход `vyh` стоят на баре исполнения 2: бар задевает 90 — стопа нет, выход «к средней» на баре 2 не срабатывает; на баре 3 — стоп."""
    s = scen({2: (100.0, 100.0, 90.0, 99.0), 3: (99.0, 99.0, 96.0, 97.0)}, vyh=[2])
    r = f(s, 0, 10, par(0.5, 1, sl=1.0))
    assert r[3][0, 0] == 2.0 and r[3][0, 2] == pytest.approx(LOG(99.0 / 99.0) + LOG(97.0 / 99.0), abs=1e-14)      # бар 2: 99 → 99; бар 3: стоп 97 по уровню
    s = scen({2: (100.0, 100.0, 98.0, 99.0), 3: (99.0, 99.2, 98.5, 99.0)}, vyh=[2, 3])
    r = f(s, 0, 10, par(0.5, 1))
    assert r[0][2] == 1.0 and r[0][3] == 0.0                                                      # `vyh` бара 2 проигнорирован, бара 3 — выход по закрытию 3


@pytest.mark.parametrize("f", ISPOLNENIYA)
def test_poka_zayavka_stoit_novyh_net_snyatie_i_novaya_zayavka(f):
    """Сигналы на барах 1, 2, 3 при dnej = 1: заявка бара 1 живёт на баре 2 (не коснулась), снимается; сигнал бара 2 игнорируется (заявка ещё стояла на этом баре); сигнал бара 3 ставит заявку,
    бар 4 её касается. Бар 3 касается заявки 99 (low 98) — её не должно быть (заявка бара 2 не ставилась)."""
    izm = {2: (100.0, 100.0, 99.5, 100.0), 3: (100.0, 100.0, 98.0, 100.0), 4: (100.0, 100.0, 98.5, 99.5)}
    r = f(scen(izm, sig={1: 1, 2: 1, 3: 1}), 0, 10, par(0.5, 1, maxh=1))
    assert r[3][:, 0].tolist() == [4.0]


@pytest.mark.parametrize("f", ISPOLNENIYA)
def test_ispolnenie_vyhoda_t_i_sleduyushchij_bar(f):
    """Исполнение e = 1 относится к выходу: выход по max_bar — по открытию бара после бара выхода; вход тот же (заявка)."""
    s = scen({2: (100.0, 100.0, 98.5, 99.5), 3: (99.5, 100.5, 99.4, 100.2), 4: (100.2, 100.6, 100.1, 100.5), 5: (101.0, 101.2, 100.8, 101.1)})
    r = f(s, 0, 10, par(0.5, 1, e=1, maxh=2))
    assert r[3][0, 0] == 2.0
    assert r[3][0, 2] == pytest.approx(LOG(100.5 / 99.0) + LOG(101.0 / 100.5), abs=1e-14)         # закрытие 4 + гэп до открытия 5, выход по открытию бара 5


def test_bez_limita_vektor_prezhnij_i_rezultat_prezhnij():
    """Вектор из 11 чисел (прежний) даёт вход по рынку: вход по закрытию бара 1."""
    s = scen({2: (100.0, 100.0, 98.5, 99.5)})
    r = bystro(s, 0, 10, par11(maxh=1))
    assert r[3][0, 0] == 1.0


def test_bystryj_raven_medlennomu_s_limitom_na_sluchajnyh_dannyh():
    rng = np.random.default_rng(37)
    sdelok = 0
    for i in range(260):
        scen_ = sluchajnyj(rng, int(rng.integers(40, 300)))
        n = len(scen_[3])
        a, b = int(rng.integers(0, 10)), int(rng.integers(n // 2, n + 1))
        p = np.r_[sluchajnye_parametry(rng), [float(rng.choice([0.25, 0.5, 1.0, 1.5])), float(rng.integers(1, 6))]]
        x, y = bystro(scen_, a, b, p), medlenno(scen_, a, b, p)
        for u, v, imya in zip(x, y, ("pos", "gross", "kom", "sdelki")):
            assert u.shape == v.shape and np.array_equal(u, v), (i, imya, p)
        sdelok += len(x[3])
    assert sdelok > 400


def test_limit_ne_vse_signaly_ispolnyayutsya():
    """Содержательность сверки: при x = 1,5 и dnej = 1 заявок исполняется заметно меньше, чем входов по рынку."""
    rng = np.random.default_rng(5)
    rynok = limit = 0
    for _ in range(40):
        s = sluchajnyj(rng, 250)
        rynok += len(bystro(s, 0, 250, par11(maxh=3))[3])
        limit += len(bystro(s, 0, 250, par(1.5, 1, maxh=3))[3])
    assert 0 < limit < rynok
