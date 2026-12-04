"""Общие помощники тестов M1: синтетические цены и кэш позиций, эталонная (независимая) реализация отбора.
Позиции игрушечной стратегии — функция только цен до бара включительно (как у стратегий исходного кода)."""
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

from m_chtenie import Kesh  # noqa: E402

DNI = pd.bdate_range("2016-01-04", "2026-02-03").values.astype("datetime64[D]")
ANAL = {"S5": ([{"L": 5}, {"L": 10}, {"L": 20}], [{"napr": 1}, {"napr": -1}], [{"por": 0.0}, {"por": 0.01}])}
RAZMERY = {"S5": (3, 2, 2)}


def lr_iz_cen(c):
    lr = np.zeros(len(c))
    lr[:-1] = np.log(c[1:] / c[:-1])
    return lr


def ceny(seed, n=len(DNI), dryf=0.0003):
    r = np.random.default_rng(seed)
    return 100 * np.exp(np.cumsum(r.normal(dryf, 0.012, n)))


def pozicii_igr(c):
    """(12, n) int8: L ∈ {5,10,20} × направление ∈ {+1,−1} × порог ∈ {0; 1 %}; pos[t] зависит от c[:t+1]."""
    cs = np.concatenate([[0.0], np.cumsum(c)])
    rows = []
    for L, napr, por in product((5, 10, 20), (1, -1), (0.0, 0.01)):
        sma = np.full(len(c), np.nan)
        sma[L - 1:] = (cs[L:] - cs[:-L]) / L
        dev = np.nan_to_num(c / sma - 1.0)
        rows.append((napr * np.sign(dev) * (np.abs(dev) > por)).astype(np.int8))
    return np.array(rows)


def kesh_iz_rjadov(poz_po_tikeru, lr_po_tikeru, warmup=20, opis=None, razmery=None, dni=None):
    """Кэш из готовых матриц позиций (строки = конфигурации; одинаковые строки схлопываются, как в m_kesh.py).
    Без opis/razmery — плоская сетка: каждая строка — отдельная сигнальная точка."""
    poz, ryady = {}, {}
    nrow = len(next(iter(poz_po_tikeru.values())))
    if opis is None:
        opis, razmery = {"S5": ([{"i": i} for i in range(nrow)], [{}], [{}])}, {"S5": (nrow, 1, 1)}
    for t, P in poz_po_tikeru.items():
        uniq, index, vid = [], np.zeros(len(P), dtype=np.int32), {}
        for i, row in enumerate(P):
            k = row.tobytes()
            if k not in vid:
                vid[k] = len(uniq)
                uniq.append(row)
            index[i] = vid[k]
        poz[("S5", t)] = (np.array(uniq, dtype=np.int8), index)
        lr = lr_po_tikeru[t]
        d = (dni or {}).get(t, DNI)
        ryady[t] = np.vstack([d.astype(np.int64).astype(np.float64), np.exp(np.cumsum(lr)), lr])
    return Kesh(poz=poz, ryady=ryady, razmery=razmery, warmup=warmup, opisanie=lambda s: opis[s])


def kesh_iz_cen(c_po_tikeru, warmup=20):
    return kesh_iz_rjadov({t: pozicii_igr(c) for t, c in c_po_tikeru.items()},
                          {t: lr_iz_cen(c) for t, c in c_po_tikeru.items()}, warmup, ANAL, RAZMERY)


def chistaya(row, lr, comm):
    return row * lr - comm * np.abs(np.diff(row, prepend=0.0))


def kriterij_znach(net, row, god, kr):
    """Эталон критерия на окне: net — чистая доходность окна, row — позиции окна, god — год каждого бара."""
    s = net.std(ddof=1)
    sh = net.mean() / s * np.sqrt(252) if s > 1e-12 else 0.0
    if kr == "sharp":
        return sh, 0.0
    if kr == "dohodnost":
        return net.sum() / (len(net) / 252.0), sh
    if kr == "dohodnost_k_prosadke":
        cum = np.cumsum(net)
        return net.sum() / max((np.maximum.accumulate(cum) - cum).max(), 1e-3), sh
    ys = [(net[god == g].sum() > 0) for g in np.unique(god) if (god == g).sum() >= 60]
    return (float(np.mean(ys)) if ys else 0.0), sh


def vhody(row):
    nz = row != 0
    prev = np.concatenate([[False], nz[:-1]])
    return int((nz & ~prev).sum())


def otbor_etalon(kesh, t, iT, v, a=None):
    """Эталон: по окну [a, iT−1) — список лучших конфигураций бумаги (оценка по убыванию, вторичный ключ, номер)."""
    pos, index = kesh.poz("S5", t)
    a = kesh.warmup if a is None else a
    b = iT - 1
    lr, god = kesh.lr(t), kesh.daty(t).astype("datetime64[Y]").astype(int) + 1970
    sc = []
    for c in range(len(index)):
        row = pos[index[c]][a:b].astype(float)
        net = chistaya(row, lr[a:b], v["komissiya_otbora"])
        s1, s2 = kriterij_znach(net, row, god[a:b], v["kriterij"])
        sc.append((-s1, -s2, c, vhody(row)))
    return sc


def top_etalon(sc, k, dop):
    return [c for _, _, c, _ in sorted(x for x in sc if dop(x))[:k]]


def srednij_rang(kesh, tikery, iT, v):
    """Эталон obshchie: средний ранг по бумагам (ничьи — средний ранг), меньше — лучше."""
    r = []
    for t in tikery:
        sc = otbor_etalon(kesh, t, iT, v)
        r.append(rankdata([x[0] for x in sc]))
    return np.mean(r, axis=0)
