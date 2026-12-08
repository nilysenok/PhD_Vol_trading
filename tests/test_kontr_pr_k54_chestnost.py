"""K54, честность: порча баров после момента решения и будущих дней не меняет сигнал (сторону, базу цели) и бар / цену входа ни у `polosa_chas`, ни у `polosa_den` (для дневного блока — порча дня D + 1 и позже
не меняет решение дня D); контроли: порча баров окна и бара сигнала — меняет. Ранг оборота у `porog_likvid` — в `test_kontr_pr_k54_likvid.py`. Сети и настоящих данных нет."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k54 as T
from moex_volatility.kontr.pravila import polosa_chas, polosa_den, vnutridnevnye as vn
from test_kontr_pr_k54_chas import D0, dolgaya, signaly
from test_kontr_pr_k54_den import DL, ISTORIYA, Z, P, kr, sd

B_V_DNE = 36                      # номер последнего бара часа 15:00 в дне (глобально 55 + 36 = 91)


def sluchajnyj_bar(rng, minuta):
    o = 100.0 + rng.normal(0.0, 8.0)
    c = o + rng.normal(0.0, 4.0)
    return (minuta, o, max(o, c) + abs(rng.normal(0.0, 1.0)), min(o, c) - abs(rng.normal(0.0, 1.0)), c)


def isporchennye(rng, posle, dobavit_den=True):
    """[D0, день 1] с бараами дня 1 после номера `posle` (в дне) случайными, плюс случайный день 2."""
    d1 = [b if i <= posle else sluchajnyj_bar(rng, b[0]) for i, b in enumerate(dolgaya())]
    dop = [[sluchajnyj_bar(rng, 590 + 10 * i) for i in range(55)]] if dobavit_den else []
    return [D0, d1] + dop


@pytest.mark.parametrize("seed", range(6))
def test_chestnost_chas_porcha_posle_signalnogo_chasa_signal_i_vhod_prezhnie(seed):
    p = T.pravila("polosa_chas", T.blok_chas(), "S2")
    et = signaly([D0, dolgaya()], p)[(1, 15)]
    rng = np.random.default_rng(seed)
    dd = isporchennye(rng, B_V_DNE)                                                          # порчены все бары после последнего бара часа 15:00 и весь день 2
    assert signaly(dd, p)[(1, 15)] == et
    x = T.sdelki(polosa_chas, dd, p, 0)[0]
    assert (x[0], float(x[1]), x[4]) == (91, 90.0, 1)                                         # «закрытие t»: бар и цена входа прежние


@pytest.mark.parametrize("seed", range(6))
def test_chestnost_chas_sledujuschij_bar_cena_vhoda_posle_nego_prezhnyaya(seed):
    p = T.pravila("polosa_chas", T.blok_chas(), "S2")
    dd = isporchennye(np.random.default_rng(seed), B_V_DNE + 1)                              # бар 92 (открытие входа) цел, порчены бары с 93
    x = T.sdelki(polosa_chas, dd, p, 1)[0]
    assert (x[0], float(x[1]), x[4]) == (92, 90.0, 1) and signaly(dd, p)[(1, 15)] == (1, pytest.approx(100.4))


@pytest.mark.parametrize("seed", range(4))
def test_chestnost_chas_kontrol_porcha_okna_i_signalnogo_bara_menyaet(seed):
    p = T.pravila("polosa_chas", T.blok_chas(), "S2")
    rng = np.random.default_rng(100 + seed)
    d1 = dolgaya()
    okno = [b if not (1 + 6 * 4 <= i <= 6 + 6 * 4) else sluchajnyj_bar(rng, b[0]) for i, b in enumerate(d1)]          # часы 14:00 (порчены бары окна)
    assert signaly([D0, okno], p).get((1, 15)) != signaly([D0, d1], p)[(1, 15)]
    signalnyj = [b if i != B_V_DNE else (b[0], 90.0, 90.0, 90.0, 93.0) for i, b in enumerate(d1)]                    # закрытие бара сигнала 93 вместо 90
    assert float(T.sdelki(polosa_chas, [D0, signalnyj], p, 0)[0][1]) == 93.0 != 90.0


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("sila,sid,cl,k", [("polosa", "S2", DL, 6), ("z", "S1", Z, 9)])
def test_chestnost_den_porcha_dnya_D_plus_1_i_pozzhe_reshenie_prezhnee(seed, sila, sid, cl, k):
    p = P(sila, sid, cel=0.5 if sila == "z" else None)
    vh0 = K.istochnik([K.pl(c) for c in cl]).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    dl0, _, r30 = polosa_den.signal(vh0, vn.Dni(vh0), p.polosa_den)
    rng = np.random.default_rng(seed)
    isp = list(cl[:k + 1]) + list(100.0 * np.exp(rng.normal(0.0, 0.2, len(cl) - k - 1)))                # дни после D случайные
    vh = K.istochnik([K.pl(c) for c in isp]).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    dl, _, r3 = polosa_den.signal(vh, vn.Dni(vh), p.polosa_den)
    assert dl0[k] and dl[k] and (np.isnan(r3[k]) or r3[k] == r30[k])
    x0, x = sd(cl, p, 0), sd(isp, p, 0)
    assert kr(x0)[0][:2] == kr(x)[0][:2] and kr(x0)[0][4] == kr(x)[0][4] == 1                         # бар и цена входа по закрытию D, сторона


@pytest.mark.parametrize("sila,sid,cl,k,den", [("polosa", "S2", DL, 6, 6), ("polosa", "S2", DL, 6, 3), ("z", "S1", Z, 9, 9), ("z", "S1", Z, 9, 6), ("z", "S1", Z, 9, 4)])
def test_chestnost_den_kontrol_porcha_dnya_D_i_okna_menyaet(sila, sid, cl, k, den):
    p = P(sila, sid, cel=0.5 if sila == "z" else None)
    isp = list(cl)
    isp[den] = cl[den] * 1.2
    r0, r1 = (polosa_den.signal(vh, vn.Dni(vh), p.polosa_den) for vh in (K.istochnik([K.pl(c) for c in x]).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya") for x in (cl, isp)))
    assert not (np.array_equal(r0[0], r1[0]) and np.array_equal(r0[1], r1[1]) and np.allclose(r0[2], r1[2], equal_nan=True))
