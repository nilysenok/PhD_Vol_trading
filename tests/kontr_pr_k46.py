"""K46: общее для тестов `test_kontr_pr_k46_*` — синтетика блока `shok`, `razryv_otkr.sila = vchera_z / vchera_polosa` и `razryv_otkr.ili` (10-минутные бары руками, помощник K28). Сети и настоящих данных нет.

`shok`: день — 12 баров (индекс бара в ряду: день 0 — 0…11, день 1 — 12…23; начало бара i — 09:50 + 10·i минут). «Тихий» бар i: чётный (100; 100,15; 99,95; 100,1), нечётный (100; 100,05; 99,85; 99,9) —
доходность бара ±0,1 %, закрытия чередуются 100,1 / 99,9. Выброс вниз: (100; 100; 97,9; 98) — доходность −2 %. Окно `okno` = 5: первый бар с оценкой — бар 5.
`vchera`: история — плоские дни по закрытиям (чередуются 100 и 101), день D — свои бары; независимые формулы — циклами и `statistics`.
"""
import statistics

import numpy as np

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import razryv_otkr, shok, signaly, vchera_sila, vnutridnevnye as vn

VYBROS = (100.0, 100.0, 97.9, 98.0)
VYBROS_VVERH = (100.0, 102.1, 100.0, 102.0)


def tihij(i):
    return (100.0, 100.15, 99.95, 100.1) if i % 2 == 0 else (100.0, 100.05, 99.85, 99.9)


def den_shok(**izm):
    """12 тихих баров; izm = {b5: (o, h, l, c)} — замена бара (ключ — b + номер в дне)."""
    b = [tihij(i) for i in range(12)]
    for k, x in izm.items():
        b[int(k[1:])] = x
    return b


def blok_shok(sila="z", okno=5, porog=2.0, s="09:50", do="11:40", maks=None, cel=None, h=3):
    return {"sila": sila, "okno": okno, "porog": porog, "s": s, "do": do, "maks_signalov": maks, "cel": cel, "uderzhanie": h}


def pravila_shok(sila="z", napravleniya="obe", **kw):
    """Набор правил с блоком `shok` (S1 — для `z`, S2 — для `polosa`)."""
    s1, s2 = (K.pravila_d("shok", blok_shok(x, **kw), napravleniya) for x in ("z", "polosa"))
    return getattr(K.variant_(s1, s2), "S1" if sila == "z" else "S2")


def ryad(dni, tiker="AFLT"):
    return K.istochnik(dni).ryad("10m", "osnovnaya", tiker, False, "osnovnaya")


def signal_shok(dni, p, modul=shok):
    vh = ryad(dni)
    return modul.signal(vh, vn.Dni(vh), p.shok)


def sdelki_shok(ist, p, e=0, chislo=None, tiker="AFLT", modul=shok):
    """Сделки `shok.sdelki` по бумаге: [(бар входа, цена входа, бар выхода, цена выхода, сторона)]; фильтры не мешают."""
    vh = ist.ryad("10m", "osnovnaya", tiker, False, "osnovnaya")
    return modul.sdelki(vh, vn.Dni(vh), (np.ones(vh.n, dtype=bool),) * 2, p, e, 0, chislo)


def ist_dvuh(dni_a, dni_b, obratno=False):
    """Источник из двух бумаг (AFLT и ALRS); obratno — порядок бумаг в данных обратный."""
    a, b = K.df_iz(dni_a), K.df_iz(dni_b)
    d = {"ALRS": b, "AFLT": a} if obratno else {"AFLT": a, "ALRS": b}
    return signaly.Istochnik(lambda tf: d, lambda tf: K.indeks_df(len(dni_a)), None)


def sluchajnye_bary(rng, n_dnej, nb=12, shag=0.004):
    """Случайное блуждание: n_dnej дней по nb баров (o, h, l, c); бар начинается с закрытия предыдущего."""
    p, dni = 100.0, []
    for _ in range(n_dnej):
        den = []
        for _ in range(nb):
            c = p * (1.0 + rng.normal(0.0, shag))
            den.append((p, max(p, c) * 1.0005, min(p, c) * 0.9995, c))
            p = c
        dni.append(den)
    return dni


def etalon_shok(dni, okno, porog, sila, s, do):
    """Независимая формула (циклы, `statistics`): (длинная, короткая) по барам ряда из списка дней; бар b — только по барам ≤ b, последний бар дня сигнала не даёт."""
    bary = [b for den in dni for b in den]
    nb = len(dni[0])
    n = len(bary)
    dl, kr = [False] * n, [False] * n
    for b in range(okno, n):
        mn = 590 + 10 * (b % nb)
        if not (s <= mn <= do) or b % nb == nb - 1:
            continue
        if sila == "z":
            r = [x[3] / x[0] - 1.0 for x in bary[b - okno:b]]
            sd = statistics.stdev(r)
            if sd == 0.0:
                continue
            rb = bary[b][3] / bary[b][0] - 1.0
            dl[b], kr[b] = rb < 0 and abs(rb) > porog * sd, rb > 0 and abs(rb) > porog * sd
        else:
            c = [x[3] for x in bary[b - okno:b]]
            sma, sd = statistics.fmean(c), statistics.stdev(c)
            if sd == 0.0:
                continue
            dl[b] = bary[b][3] < sma - porog * sd and bary[b - 1][3] >= sma - porog * sd
            kr[b] = bary[b][3] > sma + porog * sd and bary[b - 1][3] <= sma + porog * sd
    return np.array(dl), np.array(kr)


def dni_vchera(zakr, den):
    """Плоские дни по закрытиям zakr и день D — den (список баров)."""
    return [K.pl(c) for c in zakr] + [den]


def blok_vchera(sila="vchera_z", okno=5, porog=2.0, cel=0.5, **kw):
    return {"sila": sila, "okno": okno, "porog": porog, "cel": cel, "vyhod_vremya": None, **kw}


def pravila_vchera(sila="vchera_z", napravleniya="obe", **kw):
    """Набор правил с `razryv_otkr.sila = vchera_z` (S1) либо `vchera_polosa` (S2); S1 / S2 другой стороны — `z` / `polosa`."""
    z = K.pravila_d("razryv_otkr", blok_vchera("vchera_z", **kw), napravleniya)
    p = K.pravila_d("razryv_otkr", blok_vchera("vchera_polosa", **kw), napravleniya)
    return getattr(K.variant_(z, p), "S1" if sila == "vchera_z" else "S2")


def signal_vchera(zakr, den, p, modul=vchera_sila):
    """(длинная, короткая) по дням ряда."""
    vh = K.istochnik(dni_vchera(zakr, den)).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    return modul.signal(vn.Dni(vh), p.razryv_otkr)


def sdelki_vchera(zakr, den, p, e=0, modul=razryv_otkr, chislo=None, sob=None, div=False):
    vh = K.istochnik(dni_vchera(zakr, den), sob=sob).ryad("10m", "osnovnaya", "AFLT", div, "osnovnaya")
    return modul.sdelki(vh, vn.Dni(vh), (np.ones(vh.n, dtype=bool),) * 2, p, e, 0, None, chislo)


def etalon_vchera_z(zakr, okno, porog, D):
    """Независимая формула: (длинная, короткая) для дня D по закрытиям zakr; None — нет окна. σ (ddof = 1) — r(d) = C(d) / C(d−1) − 1, d = D−1−okno … D−2."""
    if D < okno + 2:
        return None
    sd = statistics.stdev([zakr[d] / zakr[d - 1] - 1.0 for d in range(D - 1 - okno, D - 1)])
    r = zakr[D - 1] / zakr[D - 2] - 1.0
    return (sd > 0 and r < -porog * sd), (sd > 0 and r > porog * sd)


def etalon_vchera_polosa(zakr, okno, porog, D):
    """Независимая формула: SMA и σ (ddof = 1) по закрытиям C(D−1−okno) … C(D−2); C(D−1) вне полосы, C(D−2) внутри."""
    if D < okno + 1:
        return None
    w = zakr[D - 1 - okno:D - 1]
    sma, sd = statistics.fmean(w), statistics.stdev(w)
    niz, verh = sma - porog * sd, sma + porog * sd
    vnutri = niz <= zakr[D - 2] <= verh
    return (sd > 0 and vnutri and zakr[D - 1] < niz), (sd > 0 and vnutri and zakr[D - 1] > verh)


def zakr_sluchajnye(rng, n):
    return [float(x) for x in 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.01, n))]
