"""K48: общее для тестов `test_kontr_pr_k48_*` — синтетика `razryv_otkr.zapret_korotkih`, `porog_storon`, `filtr_dlinnyh`, `sila = diapazon` (10-минутные бары руками, помощники K28, K42, K47). Сети и настоящих данных нет.

Дни — списки 12 баров (o, h, l, c); индекс первого бара дня k в ряду — 12·k. `S1(**kw)` — набор правил S1: `z`, окно 5, порог 1,5, цель 0,5 с полями блока kw; `diap(**kw)` — S1 с `sila = diapazon`.
`ist_dat(dni, X)` — те же дни с календарными датами: день D (последний) — X, предыдущие — на 1, 2, … суток раньше. Периоды запрета — файл во временном каталоге (`zk.FAJL`).
"""
import math

import numpy as np
import pandas as pd

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import razryv_otkr, signaly, vnutridnevnye as vn


def S1(**kw):
    return K.variant_(K.pravila_d("razryv_otkr", {**K.ro("z", 5, 1.5, 0.5), **kw}), K.pravila_d("razryv_otkr", K.ro("polosa_doh", 5, 1.0, 0.5))).S1


def diap(okno=5, porog=0.0, cel=0.5, **kw):
    return K.variant_(K.pravila_d("razryv_otkr", {"sila": "diapazon", "okno": okno, "porog": porog, "cel": cel, "vyhod_vremya": None, **kw}),
                      K.pravila_d("razryv_otkr", K.ro("polosa_doh", 5, 1.0, 0.5))).S1


def den(c, o=None):
    """Плоский день (12 баров) с закрытием c; o — открытие первого бара (по умолчанию c)."""
    o = c if o is None else o
    return [(o, max(o, c), min(o, c), c)] + [(c, c, c, c)] * 11


def dni_zakr(zakr, d):
    """Плоские дни по закрытиям zakr и день D = d."""
    return [K.pl(c) for c in zakr] + [d]


def ryad(ist, div=False):
    return ist.ryad("10m", "osnovnaya", "AFLT", div, "osnovnaya")


def ist_dat(dni, X):
    """Источник одной бумаги AFLT; день D — календарная дата X (строка), предыдущие — на сутки раньше каждый."""
    df = K.df_iz(dni)
    n = len(dni)
    mp = dict(zip(K.daty(n), [pd.Timestamp(X) - pd.Timedelta(days=n - 1 - i) for i in range(n)]))
    dd = df["datetime"].dt.normalize()
    df["datetime"] = dd.map(mp) + (df["datetime"] - dd)
    return signaly.Istochnik(lambda tf: {"AFLT": df}, lambda tf: K.indeks_df(n), None)


def sdelki(ist, p, e=0, modul=razryv_otkr, vn_mod=None, chislo=None):
    """Сделки `modul.sdelki` по AFLT: [(бар входа, цена входа, бар выхода, цена выхода, сторона)]. vn_mod — модуль `vnutridnevnye` (настоящий либо мутантный), чьё `dopusk` даёт допуск баров
    (None — все бары разрешены, фильтры не мешают)."""
    vh = ryad(ist)
    p0 = (np.ones(vh.n, dtype=bool),) * 2
    dop = p0 if vn_mod is None else vn_mod.dopusk(ist, vh, "AFLT", p, False, "osnovnaya")
    return modul.sdelki(vh, vn.Dni(vh), dop, p, e, 0, None, chislo)


def sluchajnyj_bar(rng, c0):
    o = c0 * (1.0 + rng.uniform(-0.015, 0.015))
    c = o * (1.0 + rng.uniform(-0.015, 0.015))
    return (o, max(o, c) * (1.0 + rng.uniform(0, 0.01)), min(o, c) * (1.0 - rng.uniform(0, 0.01)), c)


def sluchajnye_dni(rng, n, c0=100.0, gap=0.02):
    """n дней по 12 баров — случайное блуждание от c0; между днями ночной разрыв N(0, gap) в долях цены."""
    out = []
    for _ in range(n):
        bary, c = [], c0 * math.exp(rng.normal(0.0, gap))
        for _ in range(12):
            b = sluchajnyj_bar(rng, c)
            bary.append(b)
            c = b[3]
        out.append(bary)
        c0 = c
    return out
