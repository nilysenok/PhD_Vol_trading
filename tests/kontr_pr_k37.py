"""K37: общее для тестов `test_kontr_pr_k37_*` — синтетика полей `razryv_otkr.maks_signalov`, `razryv_otkr.otnositelno_indeksa` (17 рядов и индекс, 10-минутные бары руками, помощник K28),
`vhod_limit` (автомат на массивах, помощник `test_kontr_pr_avtomat`) и `dop.sobytie` (дневные бары руками, помощник K36). Сети и настоящих данных нет.

День D = 6 после шести плоских дней истории (закрытия 100, 101, 100, 101, 100, 101); окно 5, порог 1,5; бумага с разрывом z·σ открывается в 101·e^{z·σ} и весь день D стоит на этом уровне (вход «закрытие t» — бар 72).
Индекс — по одному плоскому уровню на день: открытие первого бара дня = закрытие дня, поэтому g^инд(D) = ln(C^инд(D) / C^инд(D−1)).
"""
import math

import numpy as np
import pandas as pd

import kontr_pr_k28 as K
from kontr_pr_k25 import mutirovat
from moex_volatility.kontr.pravila import razryv_otkr, shirota, signaly, variant

BUMAGI = shirota.BUMAGI
COMM = K.COMM
R = [math.log(b / a) for a, b in zip(K.ISTORIYA[:-1], K.ISTORIYA[1:])]
SIGMA = (sum((x - sum(R) / 5) ** 2 for x in R) / 4) ** 0.5          # σ доходностей окна 5 для дня D = 6
C0 = K.ISTORIYA[-1]                                                   # закрытие дня D−1 = 101
BAR_D = 6 * K.NB                                                      # индекс первого бара дня D


def dni_z(z, hvost=1):
    """Дни: история, день D с открытием C0·e^{z·σ} (весь день на этом уровне), `hvost` дней дальше на том же уровне."""
    o = C0 * math.exp(z * SIGMA)
    return [K.pl(c) for c in K.ISTORIYA] + [K.pl(o)] * (1 + hvost)


def istochnik17(z_po_bumagam, ind=None, tikery=BUMAGI, hvost=1, porcha=None):
    """Источник 17 бумаг: z_po_bumagam — {тикер: z разрыва дня D} (остальные — без разрыва, z = 0); porcha(тикер, дни) → дни (искажение). Порядок тикеров — порядок `tikery`."""
    dfs = {}
    for t in tikery:
        dni = dni_z(z_po_bumagam.get(t, 0.0), hvost)
        dfs[t] = K.df_iz(porcha(t, dni) if porcha else dni)
    n = len(next(iter(dfs.values())))
    idf = K.indeks_df(len(dni_z(0.0, hvost))) if ind is None else ind
    return signaly.Istochnik(lambda tf: dfs, lambda tf: idf, None), n


def variant37(blok, **kw):
    """Вариант: S1 (`z`) и S2 (`polosa_razryva`) с блоком `razryv_otkr` (поля `blok` — в оба блока)."""
    return variant.iz_slovarya({"id": "k37", "S1": K.pravila_d("razryv_otkr", {**K.ro("z", 5, 1.5), **blok}, **kw),
                                "S2": K.pravila_d("razryv_otkr", {**K.ro("polosa_razryva", 5, 1.5), **blok}, **kw), "den": "osnovnaya"})


def sdelki17(ist, p, bumagi=BUMAGI, es=(0, 1), modul=razryv_otkr, n=None):
    """{e: {тикер: массив сделок (k, 4)}} блока `razryv_otkr` набора правил p (S1)."""
    n = n or len(ist.ryad("10m", "osnovnaya", bumagi[0], False, "osnovnaya").c)
    x = modul.baru(ist, "S1", p, es, tuple(bumagi), COMM, 0, False, "osnovnaya", {t: (0, n) for t in bumagi})
    return {e: {t: x[3][e][t][0] for t in bumagi} for e in es}


def torgovali(sd, e=0):
    """Тикеры, по которым есть хотя бы одна сделка (исполнение e)."""
    return sorted(t for t, a in sd[e].items() if len(a))


def indeks_gi(gi, n=8, hvost_gi=0.0):
    """Индекс: закрытия дней 0…5 равны 1000, дня D — 1000·e^{gi}, дальше — как день D·e^{hvost_gi}."""
    c = [1000.0] * 6 + [1000.0 * math.exp(gi)] + [1000.0 * math.exp(gi + hvost_gi)] * (n - 7)
    return K.indeks_df(n, close=c)


def bez_dnya_indeksa(idf, den_nomer):
    """Индекс без дня с номером den_nomer (по рабочим дням с 05.01.2015)."""
    d = K.daty(den_nomer + 1)[den_nomer].date()
    return idf[idf["datetime"].dt.date != d].reset_index(drop=True)


def bez_pervogo_bara(idf, den_nomer):
    """Индекс без первого бара дня den_nomer (первый бар индекса этого дня начинается на 10 минут позже бумаги)."""
    d = K.daty(den_nomer + 1)[den_nomer].date()
    dd = idf[idf["datetime"].dt.date == d]
    return idf.drop(dd.index[0]).reset_index(drop=True)


def df_dnevnoj(bary, start="2020-01-01"):
    """Дневные бары из [(open, high, low, close)] (даты — рабочие дни)."""
    d = pd.bdate_range(start, periods=len(bary))
    return pd.DataFrame([(d[i], *b, 1000.0, "den") for i, b in enumerate(bary)], columns=["datetime", "open", "high", "low", "close", "volume", "sessiya"])


def mut(modul, staroe, novoe):
    return mutirovat(modul, staroe, novoe)
