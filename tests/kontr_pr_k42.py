"""K42: общее для тестов `test_kontr_pr_k42_*` — синтетика `razryv_otkr.sila = polosa_doh` и `razryv_otkr.podtverzhdenie` (10-минутные бары руками, помощник K28). Сети и настоящих данных нет.

`polosa_doh`: закрытия дней 0…5 (`ZAKR`) дают доходности +10 %, −10 %, +10 %, −10 %, +10 %; день D = 6 — плоский, с открытием O.
`podtverzhdenie`: история — `ISTORIYA` (последнее закрытие 101), `sila = z`, окно 5, порог 1,5, цель 0,5; день D = 6 — 12 баров (индекс бара в ряду — 72 + номер бара в дне).
Длинная (`DL`): открытие 95 (цель U = 98), бар 0 — сигнал, бар 1 — подтверждение; короткая (`KR`): открытие 107 (U = 104).
"""
import math

import numpy as np

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import razryv_otkr, signaly, variant, vnutridnevnye as vn

ZAKR = (100.0, 110.0, 99.0, 108.9, 98.01, 107.811)
D0 = 72                                                      # индекс первого бара дня D = 6 в ряду (6 дней × 12 баров)


def ryad(dni):
    return K.istochnik(dni).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")


def signal(dni, r, modul=razryv_otkr):
    vh = ryad(dni)
    return modul.signal(vh, vn.Dni(vh), r)


def ruchnoj(zakr, okno, k):
    """Независимая формула (циклы): (m, σ ddof = 1) по доходностям r(k−okno) … r(k−1), r(d) = C(d) / C(d−1) − 1; None — нет окна."""
    if k < okno + 1:
        return None
    r = [zakr[d] / zakr[d - 1] - 1.0 for d in range(k - okno, k)]
    m = sum(r) / okno
    return m, math.sqrt(sum((x - m) ** 2 for x in r) / (okno - 1))


def dni_doh(o, zakr=ZAKR):
    """Плоские дни по закрытиям zakr и день D = len(zakr) с открытием o (плоский)."""
    return [K.pl(c) for c in zakr] + [K.pl(o)]


def blok(sila="polosa_doh", okno=5, porog=1.0, cel=None, **kw):
    return {"sila": sila, "okno": okno, "porog": porog, "cel": cel, "vyhod_vremya": None, **kw}


def s2(b):
    """Набор правил S2 с блоком `razryv_otkr` b (S1 — прежний `z`)."""
    return variant.iz_slovarya({"id": "t", "den": "osnovnaya", "S1": K.pravila_d("razryv_otkr", K.ro("z", 5, 1.5)), "S2": K.pravila_d("razryv_otkr", b)}).S2


def pravila_pod(**kw):
    """S1 `z` (окно 5, порог 1,5, цель 0,5) с `podtverzhdenie`."""
    return K.pravila("razryv_otkr", {**K.ro("z", 5, 1.5, 0.5), "podtverzhdenie": True, **kw}, "S1")


DL = [(95.0, 95.5, 94.5, 95.2), (95.2, 96.0, 95.0, 95.8), (96.0, 96.5, 95.5, 96.0)] + [(96.0, 96.5, 95.5, 96.0)] * 9
KR = [(107.0, 107.5, 106.5, 106.8), (106.8, 107.0, 106.0, 106.2), (106.0, 106.5, 105.5, 106.0)] + [(106.0, 106.5, 105.5, 106.0)] * 9


def den_(bary, **izm):
    """Копия дня bary с заменой баров: izm = {b3: (o, h, l, c)} (ключ — номер бара в дне)."""
    b = list(bary)
    for k, x in izm.items():
        b[int(k[1:])] = x
    return b


def dni(den):
    return [K.pl(c) for c in K.ISTORIYA] + [den]


def sdelki_blok(den, e=0, p=None, ist=None):
    """Сделки `razryv_otkr.sdelki` дня D = 6: [(бар входа, цена входа, бар выхода, цена выхода, сторона)] (бумага AFLT, фильтры не мешают)."""
    ist = ist or K.istochnik(dni(den))
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    return razryv_otkr.sdelki(vh, vn.Dni(vh), (np.ones(vh.n, dtype=bool),) * 2, p or pravila_pod(), e, 0)


def ist_dvuh(den_a, den_b):
    """Источник из двух бумаг (AFLT и ALRS) с историей `ISTORIYA`."""
    a, b = K.df_iz(dni(den_a)), K.df_iz(dni(den_b))
    return signaly.Istochnik(lambda tf: {"AFLT": a, "ALRS": b}, lambda tf: K.indeks_df(7), None)
