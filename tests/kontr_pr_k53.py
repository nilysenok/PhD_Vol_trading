"""K53: общее для тестов `test_kontr_pr_k53_*` — синтетика `razryv_otkr.dolya_oborota`, `sila = atr | z_mad | polosa_mad`, `za_diapazon`, `ili.porog_storon` (10-минутные бары руками, помощники K28, K48, K49, K50, K51). Сети и настоящих данных нет.

Одна бумага AFLT: `dd(zakr, o, ...)` — дни по закрытиям `zakr` (плоские 12 баров; `pl(c, h, l)` — день с размахом) и день D (открытие o, плоский день); окно 5, порог задаёт тест.
`ATR_*` — история из пяти дней с известным ATR (см. `ATR_ISTORIYA`); `MAD_*` — история с выбросом, у которой σ по MAD и обычная σ различаются.
17 бумаг (`dolya_oborota`): `T.dni17`, `T.istochnik(dni, obem)`, размер — по комиссии сделки (`razmery17`).
"""
import math
import statistics

import kontr_pr_k28 as K
import kontr_pr_k48 as T48
import kontr_pr_k49 as T49
import kontr_pr_k50 as T50
import kontr_pr_k51 as T
from moex_volatility.kontr.pravila import razryv_otkr

BUMAGI = T.BUMAGI


def pl(c, h=None, l=None):
    """Плоский день (12 баров) с закрытием c; при h, l — на баре 5 размах (c, h, l, c): high дня h, low дня l."""
    h, l = (c if h is None else h), (c if l is None else l)
    return [(c, c, c, c)] * 5 + [(c, h, l, c)] + [(c, c, c, c)] * 6


def den_d(o, h=None, l=None):
    """День D: открытие o, на баре 5 размах (o, h, l, o), закрытие o (по умолчанию плоский)."""
    return pl(o, h, l)


def pravila_s(sid="S1", pr_kw=None, b1=None, b2=None, **kw):
    """Набор правил S1 или S2: блок S1 — `z` окно 5 порог 1,5 цель 0,5 `maks_signalov` 5, S2 — `polosa_doh` (поля kw — в оба блока; b1 / b2 — замены только в S1 / S2)."""
    base = {**K.ro("z", 5, 1.5, 0.5), "maks_signalov": 5, **kw}
    s1, s2 = {**base, **(b1 or {})}, {**base, "sila": "polosa_doh", **(b2 or {})}
    return getattr(K.variant_(K.pravila_d("razryv_otkr", s1, "obe", **(pr_kw or {})), K.pravila_d("razryv_otkr", s2, "obe", **(pr_kw or {}))), sid)


def vhod(dd, p, e=0, vn_mod=None, modul=razryv_otkr):
    """Первая сделка AFLT: (бар входа, цена входа, сторона, размер) либо None; modul — `razryv_otkr` (настоящий либо мутантная копия)."""
    s = T49.sd(T49.ist(dd), p, e, modul=modul, vn_mod=vn_mod)
    return None if not s else (s[0][0], round(float(s[0][1]), 9), s[0][4], s[0][5] if len(s[0]) > 5 else 1.0)


def storona(dd, p, e=0, modul=razryv_otkr):
    x = vhod(dd, p, e, modul=modul)
    return None if x is None else x[2]


# ---- ATR: история дней 0…5 (закрытия 100, 101, 100, 101, 100, 101), TR дней 1…5 = 4; 4; 1,5; 1,5; 3,5 (H − L дней 3 и 4 — только 1) ----
ATR_ZAKR = (100.0, 101.0, 100.0, 101.0, 100.0, 101.0)
ATR_HL = {1: (103.0, 99.0), 2: (102.0, 98.0), 3: (101.5, 100.5), 4: (100.5, 99.5), 5: (103.0, 99.5)}
ATR = (4.0 + 4.0 + 1.5 + 1.5 + 3.5) / 5            # средний истинный диапазон, руб.; относительный — ATR / 101
ATR_HL_SREDNEE = (4.0 + 4.0 + 1.0 + 1.0 + 3.5) / 5  # то же без вчерашних закрытий (мутант «только H − L»)


def dd_atr(s, storona=-1, h=None, l=None, posle=()):
    """История ATR + день D с разрывом s·ATR/101 в долях (s — в единицах ATR; сторона −1 — вниз) от C(D−1) = 101: открытие 101 + storona·s·ATR; размах дня D — h, l."""
    istoriya = [pl(c, *ATR_HL[i]) if i in ATR_HL else pl(c) for i, c in enumerate(ATR_ZAKR)]
    o = 101.0 + storona * s * ATR
    return istoriya + [den_d(o, h, l)] + list(posle)


# ---- MAD: логарифмические (z_mad) либо простые (polosa_mad) доходности дней 1…5 = 0,01; −0,01; 0,02; −0,02; 0,10 ----
MAD_R = (0.01, -0.01, 0.02, -0.02, 0.10)
K_MAD = 1.4826


def mad_zakr(prostye=False):
    c = [100.0]
    for r in MAD_R:
        c.append(c[-1] * ((1.0 + r) if prostye else math.exp(r)))
    return c


def sigma_mad(r):
    """σ по MAD циклом (независимая формула)."""
    m = statistics.median(r)
    return K_MAD * statistics.median([abs(x - m) for x in r])


def dd_mad(g, prostye=False, posle=()):
    """Дни 0…5 по `MAD_R` и день D с разрывом g от C(D−1): логарифмическим (ln(O / C) = g) либо простым (O / C − 1 = g)."""
    c = mad_zakr(prostye)
    o = c[-1] * ((1.0 + g) if prostye else math.exp(g))
    return [pl(x) for x in c] + [den_d(o)] + list(posle)


# ---- za_diapazon: история K.ISTORIYA (C(D−1) = 101), день 5 с размахом [l, h], день D — открытие o (|z| > 1,5 при o ≤ 99,5 или o ≥ 102,5) ----
def dd_diap(o, h, l, posle=()):
    return [pl(c) for c in K.ISTORIYA[:5]] + [pl(101.0, h, l)] + [den_d(o)] + list(posle)


def razmery17(x, bez=None):
    """{тикер: размер сделки m} из комиссии первой сделки (комиссия = m · COMM · 2 при выходе); `x` — результат `T.baru17`, e = 0."""
    return {t: round(float(a[0][0, 3]) / (2 * K.COMM), 9) for t, a in x[3][0].items() if len(a[0])}


def razmery(dni, p, obem, modul=None):
    """{тикер: размер} по 17 бумагам (источник строится заново)."""
    return razmery17(T.baru17(T.istochnik(dni, obem), p, modul, tuple(dni)))


__all__ = ["razryv_otkr", "T48", "T50"]
