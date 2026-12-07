"""K44, честность: порча баров после момента решения и будущих дней не меняет отбор.
`obem_otkr`: решение — на закрытии первого бара дня D; вход при e = 0 — по закрытию бара 0, при e = 1 — по открытию бара 1: порча баров 1…11 дня D (при e = 1 у бара 1 — только high / low / close),
объёма этих баров и всех следующих дней сделку (бар и цену входа) не меняет. `vchera`, `vchera_sigma`: решение — на открытии дня D: порча high / low / close / объёма первого бара, баров 1…11
и следующих дней допуск дня D не меняет. Контроли: порча самого бара решения (объём первого бара D; закрытие D−1; закрытие бара 0 при e = 0; день окна σ) результат меняет."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k42 as T42
import kontr_pr_k44 as T

MAKS = {"okno": 5, "maks": 1.5}


def shum(rng, n, lo=80.0, hi=120.0):
    """n случайных баров (o, h, l, c) с l ≤ o, c ≤ h."""
    out = []
    for _ in range(n):
        a = rng.uniform(lo, hi, 4)
        out.append((float(a[0]), float(a.max()), float(a.min()), float(a[3])))
    return out


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("bary,storona", [(T.DL, 1), (T.KR, -1)])
def test_obem_porcha_posle_resheniya_ne_menyaet_vhod(seed, e, bary, storona):
    rng = np.random.default_rng(seed)
    pervye = 1 if e == 0 else 2
    den = list(bary[:pervye]) + shum(rng, 12 - pervye)
    if e == 1:                                                              # бар 1: открытие известно на входе, high / low / close — позже
        o, c = bary[1][0], den[1][3]
        den[1] = (o, max(o, c, den[1][1]), min(o, c, den[1][2]), c)
    df = T.df_ob(T42.dni(den) + [shum(rng, 12) for _ in range(3)], T.VIST + (45.0,))
    df.loc[df.index[73:84], "volume"] = rng.uniform(1.0, 1e9, 11)           # объём баров 1…11 дня D — любой
    s = T.sdelki(T.ist_iz(df), T.pravila(obem=MAKS), e)
    ozhid = (72, bary[0][3]) if e == 0 else (73, bary[1][0])
    assert len(s) == 1 and (s[0][0], float(s[0][1]), s[0][4]) == (*ozhid, storona)


def test_obem_budushchie_dni_ne_vlyayut():
    """Объёмы первых баров всех следующих дней — огромные, цены — случайные: допуск и вход дня D те же."""
    rng = np.random.default_rng(7)
    df = T.df_ob(T42.dni(T.DL) + [shum(rng, 12) for _ in range(3)], T.VIST + (45.0, 1e12, 1e12, 1e12))
    s = T.sdelki(T.ist_iz(df), T.pravila(obem=MAKS), 0)
    assert [(x[0], float(x[1])) for x in s if x[0] < 84] == [(72, 95.2)]


def test_obem_kontrol_objom_pervogo_bara_menyaet_otbor():
    assert T.sdelki_ob(T.DL, 45.0, 0, obem=MAKS) != []
    assert T.sdelki_ob(T.DL, 60.0, 0, obem=MAKS) == []


def test_obem_kontrol_zakrytie_pervogo_bara_menyaet_cenu_vhoda_pri_zakrytii_t():
    den = T42.den_(T.DL, b0=(95.0, 95.5, 94.5, 95.4))
    assert T.sdelki_ob(den, 45.0, 0, obem=MAKS)[0][1] == pytest.approx(95.4)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("bary", [T.DL, T.KR])
def test_vchera_porcha_posle_otkrytiya_ne_menyaet_dopusk(seed, bary):
    rng = np.random.default_rng(seed)
    nach = [K.pl(c) for c in K.ISTORIYA]
    o = bary[0][0]
    den = [(o, o + 1.0, o - 1.0, o + 0.5)] + shum(rng, 11)
    posle = [shum(rng, 12) for _ in range(3)]
    for vch, sigma in (("po", None), ("protiv", None), (None, {"min": 0.1})):
        a = T.maska_vchera(nach + [den] + posle, vch, sigma)
        assert (a[:7] == T.maska_vchera(nach + [K.pl(o)], vch, sigma)).all()


def test_vchera_sigma_porcha_posle_otkrytiya_ne_menyaet_dopusk():
    rng = np.random.default_rng(11)
    nach = [K.pl(c) for c in T.zakr_22(103.0)]
    a = T.maska_vchera(nach + [[(95.0, 120.0, 70.0, 100.0)] + shum(rng, 11)] + [shum(rng, 12) for _ in range(3)], None, {"min": 1.0})
    assert (a[:23] == T.maska_vchera(nach + [K.pl(95.0)], None, {"min": 1.0})).all() and a[22]


def test_vchera_kontrol_zakrytie_D_minus_1_menyaet_dopusk():
    """KR (открытие 107): при закрытии дня 5 = 101 r(D−1) > 0 и g > 0 — «protiv» отказывает; при закрытии 95 r < 0 — допускает."""
    assert not T.maska_vchera(T.dni_zakr(K.ISTORIYA, T.KR), "protiv")[6]
    assert T.maska_vchera(T.dni_zakr(K.ISTORIYA[:5] + (95.0,), T.KR), "protiv")[6]


def test_vchera_sigma_kontrol_den_okna_menyaet_dopusk():
    """Закрытие дня 19 — 140 (внутри окна σ): σ другая — граница |r| ≥ 0,9999·k·σ уже не выполняется."""
    zakr = T.zakr_22(103.0)
    kk = abs(zakr[21] / zakr[20] - 1.0) / T.ruchnoj_sigma(zakr, 22) * 0.9999
    assert T.maska_vchera(T.dni_zakr(zakr, K.pl(95.0)), None, {"min": kk})[22]
    assert not T.maska_vchera(T.dni_zakr(zakr[:19] + [140.0] + zakr[20:], K.pl(95.0)), None, {"min": kk})[22]
