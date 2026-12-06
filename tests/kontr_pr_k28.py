"""K28: общее для тестов `test_kontr_pr_k28_*` — синтетика внутридневных блоков `nochnoj` и `razryv_otkr` с известным ответом (одна бумага, 10-минутные бары руками),
карточки, независимые формулы, мутанты. Сети и настоящих данных нет.

Даты: дни — рабочие дни с понедельника 05.01.2015; в дне бары с началом 09:50, 10:00, … (индекс бара i — 09:50 + 10·i минут; 10:40 — индекс 5, 11:50 — индекс 12).
История: дни 0…5 плоские (все цены дня равны), закрытия 100, 101, 100, 101, 100, 101; окно `okno` = 5 даёт день D = 6 первым днём с оценкой.
"""
import numpy as np
import pandas as pd

from kontr_pr_k25 import mutirovat
from moex_volatility.kontr.pravila import signaly, variant

TIK = ("AFLT",)
COMM = 0.0005
NB = 12                                  # баров в дне по умолчанию
ISTORIYA = (100.0, 101.0, 100.0, 101.0, 100.0, 101.0)


def pl(c, n=NB):
    """День из n плоских баров (open = high = low = close = c)."""
    return [(c, c, c, c)] * n


def daty(n, start="2015-01-05"):
    return pd.bdate_range(start, periods=n)


def df_iz(dni, start="2015-01-05", vecher=False):
    """DataFrame 10-минутных баров из списка дней (каждый день — список (open, high, low, close)); `vecher` — добавляет вечерние бары (вне основной сессии, ряд их отбрасывает)."""
    rows = []
    for d, bary in zip(daty(len(dni), start), dni):
        for i, (o, h, l, c) in enumerate(bary):
            rows.append((d + pd.Timedelta(minutes=590 + 10 * i), o, h, l, c, 1e6, "osnovnaya"))
        if vecher:
            rows.append((d + pd.Timedelta(hours=19), 1.0, 1.0, 1.0, 1.0, 1.0, "vecher"))
    return pd.DataFrame(rows, columns=["datetime", "open", "high", "low", "close", "volume", "sessiya"])


def indeks_df(n, close=None, start="2015-01-05", nb=NB):
    """Индекс: по одному плоскому уровню на день (растущий либо заданные закрытия), nb баров в дне."""
    c = np.array(close if close is not None else 1000.0 + 10.0 * np.arange(n), dtype=float)
    return df_iz([pl(x, nb) for x in c], start)


def istochnik(dni, sob=None, ind=None, start="2015-01-05", vecher=False):
    df = df_iz(dni, start, vecher)
    idf = indeks_df(len(dni), start=start) if ind is None else ind
    return signaly.Istochnik(lambda tf: {"AFLT": df}, lambda tf: idf, sob)


def vyplaty(*pary, start="2015-01-05"):
    """{AFLT: [(последний день с дивидендом = дата дня i, D)]} из пар (i, D)."""
    d = daty(max(i for i, _ in pary) + 1, start)
    return {"AFLT": [(np.datetime64(d[i], "D"), float(x)) for i, x in pary]}


def nj(sila="z", okno=5, porog=1.5, vyhod="otkrytie", vyhod_vremya=None):
    return {"sila": sila, "okno": okno, "porog": porog, "vyhod": vyhod, "vyhod_vremya": vyhod_vremya}


def ro(sila="z", okno=5, porog=1.5, cel=None, vyhod_vremya=None):
    return {"sila": sila, "okno": okno, "porog": porog, "cel": cel, "vyhod_vremya": vyhod_vremya}


def pravila_d(imya, blok, napravleniya=None, **kw):
    """Набор правил с блоком `imya` ('nochnoj' | 'razryv_otkr'); kw — поля набора правил (фильтры и т.п.)."""
    d = {"tf_signala": "10m", "tf_vhoda": "10m", "napravleniya": napravleniya or ("dlinnye" if imya == "nochnoj" else "obe"), "vyhod": {"srednyaya": {"tip": "net"}}, imya: blok}
    d.update(kw)
    return d


def variant_(s1, s2=None, vid="k28_t", **kw):
    return variant.iz_slovarya({"id": vid, "S1": s1, "S2": s2 or s1, "den": "osnovnaya", **kw})


def pravila(imya, blok, sid="S1", **kw):
    """Набор правил (S1 или S2) варианта с блоком; у S2 `sila` блока должна быть polosa."""
    return getattr(variant_(pravila_d(imya, {**blok, "sila": "z"}, **kw), pravila_d(imya, {**blok, "sila": "polosa"}, **kw)), sid)


def baru(ist, p, modul, es=(0, 1), div=False, n=None, bumagi=TIK):
    """(pos, gro, kom, sdel) блока: `modul` — `nochnoj` / `razryv_otkr` (либо мутантная копия)."""
    n = n or len(ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya").c)
    return modul.baru(ist, "S1", p, es, bumagi, COMM, 0, div, "osnovnaya", {t: (0, n) for t in bumagi})


def dnevnoj(ist, x, e, div=False):
    """Дневные net по барам одной бумаги и исполнения e: {дата: net}, дата — 'ГГГГ-ММ-ДД'."""
    from moex_volatility.kontr.pravila import pokazateli
    vh = ist.ryad("10m", "osnovnaya", "AFLT", div, "osnovnaya")
    r = pokazateli.dnevnoj(vh.t, x[0][e]["AFLT"], x[1][e]["AFLT"], x[2][e]["AFLT"], 0, vh.n)
    return {str(d): v for d, v in zip(r["dni"], r["net"])}


def mut(modul, staroe, novoe):
    return mutirovat(modul, staroe, novoe)


def nochnoj_dni(p10=95.0, d7=None):
    """Сценарий `nochnoj`: история, день D = 6 (бары 0…9 плоские 101; бар 10 закрывается в p10; бар 11 — закрытие 94), день D′ = 7 (разрыв вверх, открытие 96)."""
    d6 = pl(101.0, 10) + [(101.0, 101.0, min(p10, 101.0), p10), (p10, p10 + 1.0, 93.5, 94.0)]
    d7 = d7 or [(96.0, 97.0, 95.5, 96.5), (96.5, 98.0, 96.0, 97.5), (97.5, 98.0, 97.0, 98.0)] + pl(98.0, 9)
    return [pl(c) for c in ISTORIYA] + [d6, d7]


def signal_ruchnoj(zakr, k, okno, porog, sila, cena, kratko=False):
    """Независимая формула (циклы, без numpy-окон): сигнал дня k по закрытиям дней `zakr` и цене решения `cena`; 'nochnoj' — cena = P, 'razryv_otkr' — cena = O.
    Возвращает +1 (длинная) / −1 (короткая) / 0. sila = 'z': σ по okno доходностям d = k−okno…k−1; 'polosa': okno−1 закрытие и цена (kratko=False: nochnoj) либо okno закрытий (kratko=True)."""
    if sila == "z":
        if k < okno + 1:
            return 0
        r = [np.log(zakr[d] / zakr[d - 1]) for d in range(k - okno, k)]
        m = sum(r) / okno
        sd = (sum((x - m) ** 2 for x in r) / (okno - 1)) ** 0.5
        if max(r) == min(r):
            return 0
        z = np.log(cena / zakr[k - 1]) / sd
        return 1 if z < -porog else (-1 if kratko and z > porog else 0)
    w = list(zakr[k - okno:k]) if kratko else list(zakr[k - okno + 1:k]) + [cena]
    if k < (okno if kratko else okno - 1) or max(w) == min(w):
        return 0
    m = sum(w) / okno
    sd = (sum((x - m) ** 2 for x in w) / (okno - 1)) ** 0.5
    return 1 if cena <= m - porog * sd else (-1 if kratko and cena >= m + porog * sd else 0)
