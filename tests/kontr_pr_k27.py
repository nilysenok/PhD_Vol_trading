"""K27: общее для тестов `test_kontr_pr_k27_*` — синтетика блока `razryv_div` с известным ответом (одна бумага, бары руками), карточка, мутанты.
Сети и настоящих данных нет.

Даты: бары 0…n−1 — рабочие дни с понедельника 05.01.2015; бар 4 — пятница 09.01.2015 (последний день с дивидендом первой выплаты), бар 5 — день отсечки g.
Бары 0…4 одинаковы: (open, high, low, close) = (100, 101, 99, 100), поэтому P0 = 100.
"""
import numpy as np
import pandas as pd

import kontr_pr_sint as S
from kontr_pr_k25 import mutirovat
from moex_volatility.kontr.pravila import razryv_div_schet, signaly, variant

TIK = ("AFLT",)
COMM = 0.0005
BAZA = [(100.0, 101.0, 99.0, 100.0)] * 5


def daty(n, start="2015-01-05"):
    return pd.bdate_range(start, periods=n)


def df_iz(bary, start="2015-01-05"):
    """DataFrame баров из списка (open, high, low, close)."""
    a = np.array(bary, dtype=np.float64)
    return pd.DataFrame({"datetime": daty(len(a), start), "open": a[:, 0], "high": a[:, 1], "low": a[:, 2], "close": a[:, 3], "volume": 1e6, "sessiya": "den"})


def vyplaty(*pary):
    """{AFLT: [(последний день с дивидендом = дата бара i, D)]} из пар (i, D)."""
    d = daty(max(i for i, _ in pary) + 1)
    return {"AFLT": [(np.datetime64(d[i], "D"), float(x)) for i, x in pary]}


def indeks(n, close=None):
    """Индекс: растущий (фильтр рынка «выше средней» открыт), либо заданные закрытия."""
    c = np.array(close if close is not None else 1000.0 + 10.0 * np.arange(n), dtype=np.float64)
    return pd.DataFrame({"datetime": daty(n), "open": c, "high": c, "low": c, "close": c, "volume": 0.0, "sessiya": "den"})


def istochnik(bary, sob, ind=None):
    df = df_iz(bary)
    return signaly.Istochnik(lambda tf: {"AFLT": df}, lambda tf: indeks(len(df)) if ind is None else ind, sob)


def rd(vyhod="uroven", **kw):
    return {"min_dolya": 0.02, "sdvig": 0, "min_razryv": 0.5, "vyhod": vyhod, "cel": 1.0, "okno": 20, **kw}


def pravila_d(razryv=None, max_bar=20, **kw):
    d = {"tf_signala": "1d", "tf_vhoda": "1d", "napravleniya": "dlinnye", "vyhod": {"srednyaya": {"tip": "net"}, "max_bar": max_bar},
         "razryv_div": razryv or rd()}
    d.update(kw)
    return d


def variant_(s1=None, s2=None, vid="rd_t", **kw):
    return variant.iz_slovarya({"id": vid, "S1": s1 or pravila_d(), "S2": s2 or pravila_d(rd("srednyaya")), "den": "fajl", **kw})


def pravila(sid="S1", razryv=None, **kw):
    """Набор правил с `razryv_div`; kw — как у `pravila_d` (max_bar, фильтры)."""
    v = variant_(pravila_d(razryv, **kw), pravila_d(razryv, **kw))
    return getattr(v, sid)


def baru(ist, p, n, es=(0, 1), div=False, modul=None, den="fajl", bumagi=TIK):
    """(pos, gro, kom, sdel) блока; modul — мутантный `razryv_div_schet` вместо настоящего."""
    return (modul or razryv_div_schet).baru(ist, "S1", p, es, bumagi, COMM, 0, div, den, {t: (0, n) for t in bumagi})


def mut(staroe, novoe):
    """Копия `razryv_div_schet` с одной текстовой заменой (вхождение ровно одно)."""
    return mutirovat(razryv_div_schet, staroe, novoe)


# сценарий А: выплата 2 руб. (последний день с дивидендом — бар 4), P0 = 100, x = 0,02; бар 5 — отсечка: закрытие 98 → r = 1,0 → вход на закрытии бара 5;
# U = 100; high бара 7 = 100,5 >= U → выход по U = 100
A = BAZA + [(97.5, 98.5, 97.0, 98.0), (98.5, 99.5, 98.0, 99.0), (99.0, 100.5, 98.8, 99.5), (99.5, 100.0, 99.0, 99.8)] + [(99.8, 100.0, 99.5, 99.9)] * 3

# сценарий С: вторая выплата (последний день с дивидендом — бар 6, отсечка — бар 7, D2 = 1, x2 = 1/99 = 0,0101) приходится на время позиции; при min_dolya = 0,01 условия входа по ней
# выполнены (r = (99 − 98,4) / 1 = 0,6 >= 0,5), но бумага в позиции — входа нет; выход по уровню 100 на баре 8 (high 100,2)
SC = BAZA + [(97.5, 98.5, 97.0, 98.0), (98.5, 99.5, 98.0, 99.0), (98.1, 98.9, 97.8, 98.4), (98.5, 100.2, 98.3, 99.9)] + [(99.9, 100.0, 99.5, 99.9)] * 3
SOB_C = vyplaty((4, 2.0), (6, 1.0))
