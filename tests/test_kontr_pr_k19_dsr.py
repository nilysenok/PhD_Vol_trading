"""K19, G4: DSR (Бейли — Лопес де Прадо). Известный ответ — пример авторов; границы: N = 1, рост N, нормальный ряд; моменты ряда по ручному счёту."""
import math

import numpy as np
import pytest

from moex_volatility.kontr.pravila import dsr

# пример авторов: годовой Шарп 2,5, T = 1250 дней, асимметрия −3, эксцесс 10, N = 100, дисперсия годовых Шарпов 0,5; у авторов год = 250 дней
GOD = 250


def primer(n=100, v_god=0.5, sr_god=2.5, t=1250, g3=-3.0, g4=10.0):
    return dsr.dsr(sr_god / math.sqrt(GOD), t, g3, g4, v_god / GOD, n)


def test_primer_avtorov_dsr_0_9004():
    assert primer() == pytest.approx(0.9004, abs=0.001)


def test_sr0_primera_avtorov():
    # √0,5·((1−γ)Φ⁻¹(0,99) + γΦ⁻¹(1 − 1/(100e))) ≈ 1,789 годовых
    assert dsr.sr0(0.5 / GOD, 100) * math.sqrt(GOD) == pytest.approx(1.789, abs=0.002)


def test_n1_sr0_nol_i_dsr_ravno_psr_protiv_nulya():
    assert dsr.sr0(0.7, 1) == 0.0
    sr, t, g3, g4 = 0.1, 500, -0.5, 6.0
    assert dsr.dsr(sr, t, g3, g4, 0.7, 1) == dsr.psr(sr, t, g3, g4, 0.0)
    ruchnoj = 0.5 * (1 + math.erf(sr * math.sqrt(t - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr * sr) / math.sqrt(2)))
    assert dsr.dsr(sr, t, g3, g4, 0.7, 1) == pytest.approx(ruchnoj, abs=1e-12)


def test_rost_n_snizhaet_dsr_i_rost_dispersii_tozhe():
    znach = [primer(n=n) for n in (1, 2, 10, 100, 1000)]
    assert all(a > b for a, b in zip(znach, znach[1:]))
    assert primer(v_god=0.2) > primer(v_god=0.5) > primer(v_god=1.0)


def test_normalnyj_ryad_formula_uproshchena():
    """Асимметрия 0, эксцесс 3: знаменатель √(1 + SR²/2)."""
    sr, t = 0.08, 800
    ozhid = 0.5 * (1 + math.erf((sr - 0.0) * math.sqrt(t - 1) / math.sqrt(1 + sr * sr / 2) / math.sqrt(2)))
    assert dsr.psr(sr, t, 0.0, 3.0) == pytest.approx(ozhid, abs=1e-12)


def test_dsr_veroyatnost_i_perepolnennyj_znamenatel():
    assert 0.0 <= primer() <= 1.0
    assert math.isnan(dsr.psr(0.5, 100, 5.0, 1.0))            # знаменатель ≤ 0 — не число, не 0 и не 1
    assert math.isnan(dsr.psr(0.1, 1, 0.0, 3.0))               # T < 2
    with pytest.raises(ValueError):
        dsr.sr0(0.1, 0)
    with pytest.raises(ValueError):
        dsr.sr0(-0.1, 5)


def test_momenty_ryada_ruchnoj_schet():
    x = np.array([1.0, -1.0, 2.0, -2.0, 0.0, 4.0])
    t, m, sd, sk, ku = dsr.momenty_ryada(x)
    d = x - x.mean()
    m2, m3, m4 = (np.mean(d ** k) for k in (2, 3, 4))
    assert t == 6 and m == pytest.approx(4 / 6) and sd == pytest.approx(math.sqrt(np.sum(d ** 2) / 5))
    assert sk == pytest.approx(m3 / m2 ** 1.5) and ku == pytest.approx(m4 / m2 ** 2)
    rng = np.random.default_rng(3)
    z = rng.standard_normal(200000)
    _, _, _, sk, ku = dsr.momenty_ryada(z)
    assert abs(sk) < 0.03 and ku == pytest.approx(3.0, abs=0.06)           # нормальное = 3, не избыточный
    assert math.isnan(dsr.momenty_ryada(np.ones(5))[3])                      # нулевой разброс


def test_dispersiya_sharpov_ddof1_i_dnevnoj():
    assert dsr.dispersiya_sharpov([1.0, 3.0]) == pytest.approx(2.0)
    assert dsr.dispersiya_sharpov([1.0]) == 0.0
    assert dsr.dnevnoj(math.sqrt(252)) == pytest.approx(1.0)


def test_mutant_N_v_popravke_ravno_1_ne_otlichim_ne_dolzhen():
    """Мутант «N = 1» завышает DSR лучшего из 100 попыток; тест границ его ловит."""
    chestnyj, mutant = primer(n=100), primer(n=1)
    assert mutant - chestnyj > 0.05
