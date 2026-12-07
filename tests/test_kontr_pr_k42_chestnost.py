"""K42, честность: порча баров ПОСЛЕ момента решения не меняет сигнал и вход. `polosa_doh` — решение на открытии дня D: порча баров 1…11 дня D и всех следующих дней сигнал дня D не меняет;
`podtverzhdenie` — решение на закрытии бара 1 (e = 0) либо открытии бара 2 (e = 1): порча баров 2…11 (при e = 1 у бара 2 — только high / low / close) и следующих дней бар и цену входа не меняет.
Контроль: порча самого бара решения (закрытие дня D−1; закрытие бара подтверждения) результат меняет."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k42 as T
from moex_volatility.kontr.pravila import razryv_otkr

R = razryv_otkr.RazryvOtkr("polosa_doh", 5, 1.0)


def shum(rng, n, lo=80.0, hi=120.0):
    """n случайных баров (o, h, l, c) с l ≤ o, c ≤ h."""
    out = []
    for _ in range(n):
        a = rng.uniform(lo, hi, 4)
        out.append((float(a[0]), float(a.max()), float(a.min()), float(a[3])))
    return out


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("o,dl,kr", [(98.0, True, False), (122.0, False, True), (107.811, False, False)])
def test_polosa_doh_porcha_posle_otkrytiya_ne_menyaet_signal(seed, o, dl, kr):
    rng = np.random.default_rng(seed)
    nach = [K.pl(c) for c in T.ZAKR]
    den = [(o, o, o, o)] + shum(rng, 11)
    posle = [shum(rng, 12) for _ in range(3)]
    d, k = T.signal(nach + [den] + posle, R)
    assert (bool(d[6]), bool(k[6])) == (dl, kr)
    d0, k0 = T.signal(nach + [K.pl(o)], R)
    assert (d[:7] == d0).all() and (k[:7] == k0).all()


def test_polosa_doh_kontrol_porcha_zakrytiya_D_minus_1_menyaet_signal():
    """Контроль: закрытие дня 5 (D−1) — 95 вместо 107,811: окно и g другие, длинной при O = 98 уже нет."""
    assert T.signal(T.dni_doh(98.0), R)[0][6]
    assert not T.signal(T.dni_doh(98.0, T.ZAKR[:5] + (95.0,)), R)[0][6]


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("bary,ozhid", [(T.DL, (73, 95.8, 1)), (T.KR, (73, 106.2, -1))])
def test_podtverzhdenie_porcha_posle_resheniya_ne_menyaet_vhod(seed, e, bary, ozhid):
    rng = np.random.default_rng(seed)
    pervye = 2 if e == 0 else 3
    den = list(bary[:pervye]) + shum(rng, 12 - pervye)
    if e == 1:                                                              # бар 2: открытие известно на входе, high / low / close — позже
        o2 = bary[2][0]
        den[2] = (o2, max(o2, den[2][1]), min(o2, den[2][2]), den[2][3])
    pos = [shum(rng, 12) for _ in range(2)]
    ist = K.istochnik(T.dni(den) + pos)
    s = [x for x in T.sdelki_blok(den, e, ist=ist) if x[0] < T.D0 + 12]
    ie, pe, storona = (ozhid[0] + e, ozhid[1] if e == 0 else bary[2][0], ozhid[2])
    assert s and s[0][0] == ie and s[0][1] == pe and s[0][4] == storona


def test_podtverzhdenie_kontrol_porcha_bara_podtverzhdeniya_menyaet_reshenie():
    """Контроль: закрытие бара подтверждения ниже открытия — сделки нет (тест видит порчу бара решения)."""
    assert T.sdelki_blok(T.DL, 0) and not T.sdelki_blok(T.den_(T.DL, b1=(95.2, 96.0, 95.0, 95.0)), 0)
