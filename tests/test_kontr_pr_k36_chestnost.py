"""K36, честность `razryv_otkr.maks` и `razryv_otkr.stop`: сигнал дня D с `maks` зависит только от открытия первого бара дня и дней ≤ D−1 (порча остальных баров дня D и всех будущих дней его не меняет;
порча открытия дня D или закрытия D−1 — меняет); сделка с остановкой не зависит от баров после бара выхода и от будущих дней (порча бара выхода — меняет). Остальное честности — `test_kontr_pr_k36_shirota.py`, `_ibs.py`."""
import numpy as np
import pytest

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import razryv_otkr, vnutridnevnye as vn
from test_kontr_pr_k36_stop import B0L, den

D0 = 70


def sluchajnye(seed=9, n=120):
    rng = np.random.default_rng(seed)
    zakr = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.015, n)))
    o = np.r_[zakr[0], zakr[:-1]] * np.exp(rng.normal(0, 0.03, n))
    return [[(a, max(a, c), min(a, c), c)] + K.pl(c, 11) for a, c in zip(o, zakr)]


def porcha(dni, den_, bary_ot=1, vse_posle=True):
    """Копия дней: в дне `den_` портятся бары с номера bary_ot, все дни после него — целиком."""
    out = [list(d) for d in dni]
    for i in range(den_, len(out) if vse_posle else den_ + 1):
        for j in range(bary_ot if i == den_ else 0, len(out[i])):
            o, h, l, c = out[i][j]
            out[i][j] = (o * 1.2, h * 1.3, l * 0.8, c * 1.1)
    return out


def signal(dni, sila, maks):
    vh = K.istochnik(dni).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    return razryv_otkr.signal(vh, vn.Dni(vh), razryv_otkr.RazryvOtkr(sila, 8, 1.0, maks=maks))


@pytest.mark.parametrize("sila", ["z", "polosa_razryva"])
def test_signal_s_maks_ne_zavisit_ot_budushchego_i_ostal_nyh_barov_dnya(sila):
    dni = sluchajnye()
    dl, kr = signal(dni, sila, 3.0)
    assert (dl | kr)[:D0].any() and (dl | kr)[D0:].any()
    dl2, kr2 = signal(porcha(dni, D0), sila, 3.0)
    assert np.array_equal(dl[:D0 + 1], dl2[:D0 + 1]) and np.array_equal(kr[:D0 + 1], kr2[:D0 + 1])


@pytest.mark.parametrize("sila", ["z", "polosa_razryva"])
def test_kontrol_znachimosti_porcha_otkrytiya_dnya_i_proshlogo_menyaet_signal(sila):
    dni = sluchajnye()
    dl, kr = signal(dni, sila, 3.0)
    for k in range(D0, D0 + 40):                               # день с сигналом после D0: порча его первого бара (открытия) меняет оценку
        if (dl | kr)[k]:
            break
    assert (dl | kr)[k]
    dl2, kr2 = signal(porcha(dni, k, 0, vse_posle=False), sila, 3.0)           # открытие ×1,2: разрыв вырастает за `maks` — входа нет
    assert not (dl2 | kr2)[k]
    dl3, kr3 = signal(porcha(dni, k - 1, 0, vse_posle=False), sila, 3.0)       # порча дня D−1 (закрытие ×1,1): оценка дня D другая
    assert not (np.array_equal(dl3, dl) and np.array_equal(kr3, kr))
    assert np.array_equal(dl3[:k - 1], dl[:k - 1]) and np.array_equal(kr3[:k - 1], kr[:k - 1])      # дни раньше испорченного не меняются


def sdelka(d6, d7=None):
    dni = [K.pl(c) for c in K.ISTORIYA] + [d6, d7 or K.pl(d6[-1][3])]
    x = K.baru(K.istochnik(dni), K.pravila("razryv_otkr", {**K.ro(cel=0.5), "stop": 0.5}, "S1", napravleniya="obe"), razryv_otkr)
    return x[3][0]["AFLT"][0][0].tolist()


def test_sdelka_s_ostanovkoj_ne_zavisit_ot_bara_posle_vyhoda_i_ot_budushchih_dnej():
    d6 = den(B0L, (95.2, 95.5, 94.9, 95.0), (95.0, 95.3, 92.0, 93.0))                 # остановка на баре 74
    osnova = sdelka(d6)
    assert osnova[0] == 72.0
    isporch = list(d6[:3]) + [(h * 1.7, h * 2, h * 0.3, h * 0.9) for (h, *_r) in d6[3:]]
    assert sdelka(isporch, [(50.0, 60.0, 40.0, 55.0)] * 12) == osnova


def test_kontrol_znachimosti_porcha_bara_vyhoda_menyaet_sdelku():
    d6 = den(B0L, (95.2, 95.5, 94.9, 95.0), (95.0, 95.3, 92.0, 93.0))
    osnova = sdelka(d6)
    d6[2] = (95.0, 95.3, 94.0, 93.0)                                                    # бар 2 не задевает W — остановки нет, выход по цели/закрытию дня
    assert sdelka(d6) != osnova
