"""K47: общее для тестов `test_kontr_pr_k47_*` — синтетика `razryv_otkr.limit`, `pereryv`, `bez_otsechki` и `napravleniya = korotkie` (10-минутные бары руками, помощники K28, K42). Сети и настоящих данных нет.

История — `ISTORIYA` (дни 0…5, последнее закрытие C(D−1) = 101), день D = 6 — 12 баров (индекс бара в ряду — 72 + номер в дне), `sila = z`, окно 5, порог 1,5, `cel` 0,5.
Длинный день: открытие O = 95, g = 95 / 101 − 1 (|g| = 0,0594059), цель U = 98; лимит `dolya` 0,25 — L = 95·(1 − 0,25·|g|) = 93,5891; 0,5 — 92,1782.
Короткий день: O = 107, U = 104, L = 107·(1 + 0,25·|g|) = 108,5891 (0,5 — 110,1782).
Даты: дни по `K.daty` (рабочие дни, начало 05.01.2015); `ist_datami` — произвольные даты дней (праздник посреди недели).
"""
import numpy as np
import pandas as pd

import kontr_pr_k28 as K
import kontr_pr_k42 as T42
from moex_volatility.kontr.pravila import razryv_otkr, signaly, vnutridnevnye as vn

D0 = 72
G = abs(95.0 / 101.0 - 1.0)
L_DL = {0.25: 95.0 * (1.0 - 0.25 * G), 0.5: 95.0 * (1.0 - 0.5 * G), 0.1: 95.0 * (1.0 - 0.1 * G)}
L_KR = {0.25: 107.0 * (1.0 + 0.25 * G), 0.5: 107.0 * (1.0 + 0.5 * G)}


def blok(sila="z", **kw):
    """Блок `razryv_otkr` (S1: z, S2: polosa_doh) с полями kw."""
    return {**K.ro(sila, 5, 1.5 if sila == "z" else 1.0, 0.5), **kw}


def pravila(napr="obe", sid="S1", var_kw=None, **kw):
    """Набор правил S1 / S2 варианта; kw — поля блока `razryv_otkr` (обе стратегии), var_kw — поля карточки (`dividendy`)."""
    s1, s2 = (K.pravila_d("razryv_otkr", blok(x, **kw), napr) for x in ("z", "polosa_doh"))
    return getattr(K.variant_(s1, s2, **(var_kw or {})), sid)


def dl(**bary):
    """Длинный день: открытие 95; bary — {'b3': (o, h, l, c)} (ключ — номер бара); бар 0 по умолчанию (95; 95,5; 94,5; 95,2)."""
    b = {0: (95.0, 95.5, 94.5, 95.2)}
    b.update({int(k[1:]): v for k, v in bary.items()})
    return [b.get(i, (95.2, 95.4, 95.1, 95.3)) for i in range(12)]


def kr(**bary):
    """Короткий день: открытие 107; бар 0 по умолчанию (107; 107,5; 106,5; 106,8), остальные (106,8; 107,0; 106,6; 106,9)."""
    b = {0: (107.0, 107.5, 106.5, 106.8)}
    b.update({int(k[1:]): v for k, v in bary.items()})
    return [b.get(i, (106.8, 107.0, 106.6, 106.9)) for i in range(12)]


def ist_datami(dni, datas=None, sob=None):
    """Источник одной бумаги AFLT; datas — даты дней (по умолчанию `K.daty`); sob — выплаты (`K.vyplaty`)."""
    df = K.df_iz(dni)
    if datas is not None:
        mp = dict(zip(K.daty(len(dni)), pd.to_datetime(list(datas))))
        den = df["datetime"].dt.normalize()
        df["datetime"] = den.map(mp) + (df["datetime"] - den)
    return signaly.Istochnik(lambda tf: {"AFLT": df}, lambda tf: K.indeks_df(len(dni)), sob)


def ryad(ist, div=False, tiker="AFLT"):
    return ist.ryad("10m", "osnovnaya", tiker, div, "osnovnaya")


def sdelki(ist, p, e=0, div=False, chislo=None, tiker="AFLT", modul=razryv_otkr):
    """Сделки `modul.sdelki` по бумаге: [(бар входа, цена входа, бар выхода, цена выхода, сторона)]; фильтры дня не мешают."""
    vh = ryad(ist, div, tiker)
    return modul.sdelki(vh, vn.Dni(vh), (np.ones(vh.n, dtype=bool),) * 2, p, e, 0, None, chislo)


def sd_den(den, p, e=0, modul=razryv_otkr):
    return sdelki(K.istochnik(T42.dni(den)), p, e, modul=modul)
