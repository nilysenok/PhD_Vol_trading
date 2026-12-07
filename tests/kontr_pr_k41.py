"""K41: общее для тестов `test_kontr_pr_k41_*` — синтетика `maks_pozicij` (дневной движок `pokazateli_schet._baru`, 17 бумаг), `razryv_otkr.vnutri` и `sila = polosa_10m` (10-минутные бары руками,
помощник K28). Сети и настоящих данных нет.

`maks_pozicij`: у каждой бумаги дневные закрытия чередуются 100 / 101 (сигнала нет), на заданных барах закрытие ломается (`dips`: тикер → {бар: закрытие}); S1 — z цены (окно 20, порог 2,0),
выход через 5 баров (`max_bar`): вход «закрытие t» на баре s — выход по закрытию бара s + 5, «следующий бар» — вход по открытию s + 1, выход по открытию s + 6 (то же решение на закрытии s + 5).
Чем ниже закрытие провала, тем сильнее сигнал (|z| больше).
"""
import types

import numpy as np
import pandas as pd

from moex_volatility.kontr.pravila import pokazateli_schet as ps, shirota, signaly, variant

BUMAGI = shirota.BUMAGI
COMM = 0.0005
N = 130
BAR = 100                                    # бар, на котором обычно ломаются закрытия
START = pd.Timestamp("2020-01-01")


def df_c(c, vol=1000.0):
    """Дневной DataFrame бумаги по закрытиям c: открытие = прошлое закрытие, high / low — на 0,01 шире."""
    c = np.asarray(c, dtype=float)
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"datetime": pd.bdate_range(START, periods=len(c)), "open": o, "high": np.maximum(o, c) + 0.01,
                         "low": np.minimum(o, c) - 0.01, "close": c, "volume": vol, "sessiya": "den"})


def zakrytiya(dips=None, n=N):
    c = np.array([100.0 + (i % 2) for i in range(n)])
    for b, x in (dips or {}).items():
        c[b] = x
    return c


def istochnik(dips, tikery=BUMAGI):
    """Источник 17 бумаг: dips — {тикер: {бар: закрытие}}; порядок словаря в источнике — порядок `tikery`."""
    dfs = {t: df_c(zakrytiya(dips.get(t))) for t in tikery}
    return signaly.Istochnik(lambda tf: dfs, lambda tf: None, None)


def pravila(m=None, mnozhitel=None, **kw):
    """Набор правил S1: z цены (окно 20, порог 2,0), выход через 5 баров; m — `maks_pozicij`; kw — поля набора правил."""
    vyh = {"srednyaya": {"tip": "net"}, "max_bar": 5}
    s1 = {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": vyh, **({} if m is None else {"maks_pozicij": m}),
          **({} if mnozhitel is None else {"ves": {"mnozhitel": mnozhitel}}), **kw}
    return variant.iz_slovarya({"id": "k41_d", "S1": s1, "S2": {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": vyh}}).S1


def pravila_variant(m=None):
    """Карточка с наборами правил S1 (`maks_pozicij` = m) и S2 — для проверки описания и хэша."""
    vyh = {"srednyaya": {"tip": "net"}, "max_bar": 5}
    return variant.iz_slovarya({"id": "t", "S1": {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": vyh, "maks_pozicij": m}, "S2": {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": vyh}})


def baru(ist, p, es=(0, 1), bumagi=BUMAGI, modul=ps):
    """(pos, gro, kom, sdel) набора правил p по барам: `pokazateli_schet._baru` (modul — мутантная копия)."""
    per = types.SimpleNamespace(konec=pd.Timestamp("2020-12-31"), nachalo=START, nachalo_okna=None)
    return modul._baru(ist, "S1", p, es, per, tuple(bumagi), COMM, False, 0, START, den="fajl")


def sdelki(x, e=0):
    """{тикер: массив сделок (k, 4)} исполнения e из результата `baru`."""
    return {t: (np.vstack(s) if s else np.zeros((0, 4))) for t, s in x[3][e].items()}


def torgovali(x, e=0):
    return sorted(t for t, a in sdelki(x, e).items() if len(a))
