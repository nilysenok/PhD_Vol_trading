"""K6, R3: распределение по полной сетке. Каждая комбинация (стратегия, сигнал, риск, исполнительный слой) применяется ОДНА ко всем 17 бумагам
на 2022–2025, портфель 1/17, комиссия 0,05 %, три исполнения; показатели — функциями metriki.py (`portfel_e._iz_net`).
Сырой результат: <куб>/r3_<S>_e<e>.npy float64 (K, 6) — порядок portfel_e.KLYUCHI (просадка положительная).
"""
import multiprocessing as mp

import numpy as np
import pandas as pd

from . import dvizhok, portfel_e
from .kub_chtenie import Kub

BLOK = 192
_KUB = _PER = None


def _zadacha(z):
    sid, e, k0, k1 = z
    p = _PER.pozicii_bloka(_KUB, sid, slice(k0, k1))
    net, q = portfel_e.net_i_q(_PER, p, e)
    return sid, e, k0, np.array([portfel_e._iz_net(_PER, net[i], q[i])[0] for i in range(k1 - k0)])


def schitat(papka, processy=6, log=print):
    global _KUB, _PER
    _KUB = Kub(papka)
    _PER = portfel_e.Period(_KUB)
    razm = dvizhok.razmery()
    zad = [(s, e, k0, min(k0 + BLOK, int(np.prod(razm[s]))))
           for s in dvizhok.STRATEGII for e in range(3) for k0 in range(0, int(np.prod(razm[s])), BLOK)]
    res = {(s, e): np.zeros((int(np.prod(razm[s])), 6)) for s in dvizhok.STRATEGII for e in range(3)}
    with mp.get_context("fork").Pool(min(processy, 8)) as pool:
        for i, (s, e, k0, v) in enumerate(pool.imap_unordered(_zadacha, zad), 1):
            res[(s, e)][k0:k0 + len(v)] = v
            if i % 100 == 0:
                log(f"  R3: {i}/{len(zad)}")
    for (s, e), v in res.items():
        np.save(_KUB.papka / f"r3_{s}_e{e}.npy", v)
    return res


def zagruzit(papka):
    return {(s, e): np.load(Kub(papka).papka / f"r3_{s}_e{e}.npy") for s in dvizhok.STRATEGII for e in range(3)}


def _stat(v, polozhit):
    q = np.quantile(v, [0.05, 0.25, 0.75, 0.95])
    return {"n": len(v), "srednee": float(v.mean()), "mediana": float(np.median(v)), "q05": q[0], "q25": q[1], "q75": q[2],
            "q95": q[3], "dolya_polozhit": float((v > 0).mean()) if polozhit else np.nan, "maksimum": float(v.max())}


def tablica(res):
    """Длинная таблица: группа × стратегия × исполнение × показатель."""
    from .tri_ispolneniya import ISPOLNENIYA
    rows = []
    for (s, e), v in sorted(res.items()):
        sg, rg, eg = dvizhok.seti(s)
        sig = v.reshape(len(sg), -1, v.shape[1]).mean(axis=1)           # среднее по риску и исполнительному слою для каждого сигнала
        for gruppa, x in (("vsya_setka", v), ("signal_sr_po_risku_i_ispolneniyu", sig)):
            for j, kl in enumerate(portfel_e.KLYUCHI):
                znak = -1.0 if kl == "prosadka_pct" else 1.0
                st = _stat(znak * x[:, j], kl == "sharpe_izbytochnyj")
                rows.append({"gruppa": gruppa, "strategiya": s, "ispolnenie": ISPOLNENIYA[e], "pokazatel": kl, **st})
    return pd.DataFrame(rows)
