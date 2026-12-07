"""K30: общее для тестов `test_kontr_pr_k30_*` — синтетика блока `razryv_otkr` с `sila = polosa_razryva` (S2): дни с заданными разрывами, независимая формула, мутанты.
Сети и настоящих данных нет. Даты и бары — как в `kontr_pr_k28` (дни — рабочие дни с 05.01.2015, 12 баров, индекс бара 09:50 + 10·i минут).

День строится по открытию O и закрытию C: бар 0 — (O, …, середина), бар 1 — (середина, …, C), дальше плоские бары C. Вход при «закрытии t» — по O, при «открытии t+1» — по середине (O + C) / 2.
Разрыв дня d — G(d) = ln(O(d) / C(d−1)); у дня 0 разрыва нет.
"""
import numpy as np

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import razryv_otkr, variant

ISTORIYA_G = (0.0, 0.02, 0.0, 0.02, 0.0, 0.01)       # разрывы дней 0…5 (G дня 0 не определён); окно 5 у дня D = 6: дни 1…5 → 0,02; 0; 0,02; 0; 0,01 → M = 0,01, S = 0,01
OKNO, POROG = 5, 2.0


def den(o, c, nb=K.NB):
    mid = (o + c) / 2
    return [(o, max(o, mid), min(o, mid), mid), (mid, max(mid, c), min(mid, c), c)] + K.pl(c, nb - 2)


def dni_po_razryvam(g, zakr=None):
    """Дни: разрыв дня d = g[d] (g[0] — игнорируется, день 0 открывается по закрытию 100), закрытия zakr[d] (умолчание 100). Возвращает (дни, закрытия, открытия)."""
    zakr = [100.0] * len(g) if zakr is None else list(zakr)
    o = [zakr[0]] + [zakr[d - 1] * float(np.exp(g[d])) for d in range(1, len(g))]
    return [den(o[d], zakr[d]) for d in range(len(g))], zakr, o


def blok(okno=OKNO, porog=POROG, sila="polosa_razryva", **kw):
    return {**K.ro(sila, okno, porog), **kw}


def pravila_s2(b=None, **kw):
    """Набор правил S2 с блоком `razryv_otkr` (по умолчанию polosa_razryva); S1 рядом — z."""
    b = b or blok()
    return variant.iz_slovarya({"id": "k30_t", "S1": K.pravila_d("razryv_otkr", {**b, "sila": "z"}, **kw),
                                "S2": K.pravila_d("razryv_otkr", b, **kw), "den": "osnovnaya"}).S2


def sdelki(dni, b=None, e=0, modul=razryv_otkr, div=False, ind=None, sob=None, **kw):
    """(ist, (pos, gro, kom, sdel), сделки одной бумаги исполнения e) S2 `polosa_razryva`; kw — поля набора правил (фильтры)."""
    ist = K.istochnik(dni, sob=sob, ind=ind)
    x = K.baru(ist, pravila_s2(b, **kw), modul, div=div)
    return ist, x, x[3][e]["AFLT"][0]


def signal_ruchnoj(g, k, okno, porog):
    """Независимая формула (циклы): +1 длинная, −1 короткая, 0 нет. M, S (ddof = 1) по `okno` последним определённым G раньше дня k; S = 0 — нет."""
    pred = [x for x in g[:k] if np.isfinite(x)][-okno:]
    if len(pred) < okno or max(pred) == min(pred) or not np.isfinite(g[k]):
        return 0
    m = sum(pred) / okno
    s = (sum((x - m) ** 2 for x in pred) / (okno - 1)) ** 0.5
    return 1 if g[k] <= m - porog * s else (-1 if g[k] >= m + porog * s else 0)


def sluchajnye_dni(seed, n=60, sg=0.01):
    """Случайные дни: разрывы N(0, sg), закрытия — случайное блуждание. Возвращает (дни, закрытия, открытия, разрывы G с NaN у дня 0)."""
    rng = np.random.default_rng(seed)
    zakr = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    g = rng.normal(0, sg, n)
    dni, zakr, o = dni_po_razryvam(g, zakr)
    gg = np.r_[np.nan, [np.log(o[d] / zakr[d - 1]) for d in range(1, n)]]
    return dni, zakr, o, gg
