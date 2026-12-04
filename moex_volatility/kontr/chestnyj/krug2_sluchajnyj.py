"""K8: W13 — контроль без модели: на каждую бумагу и год 10 случайных комбинаций сетки, голосование; 200 повторов (зерно 20261205).

Набор не читает цен и не зависит от исполнения: `nabor(sid, t, god, повтор)` — функция только номера клетки и повтора (SeedSequence), поэтому
одни и те же 10 комбинаций оцениваются при трёх исполнениях. Определения — KRUG_2_opredeleniya.md, п. 4.
"""
import multiprocessing as mp
import zlib

import numpy as np
import pandas as pd

from . import dvizhok, krug_mera as km, krug_sborka

ZERNO, POVTOROV, GODY = 20261205, 200, (2022, 2023, 2024, 2025)
_KUB = _PER = None


def nabor(sid, t, god, povtor):
    """10 различных индексов комбинаций сетки (K = 69 984 у S1, 23 328 у S2) для клетки (стратегия, бумага, год) и повтора."""
    sg, rg, eg = dvizhok.seti(sid)
    ss = np.random.SeedSequence([ZERNO, povtor, dvizhok.STRATEGII.index(sid), zlib.crc32(t.encode()), god])
    return tuple(int(k) for k in np.random.default_rng(ss).choice(len(sg) * len(rg) * len(eg), 10, replace=False))


def pozicii(kub, povtor, bumagi):
    """{sid: {t: позиции 2022–2025}} повтора: годы подряд, голосование десяти."""
    return {sid: {t: np.concatenate([krug_sborka.pozicii_goda(kub, sid, t, g, nabor(sid, t, g, povtor), "golos") for g in GODY]) for t in bumagi}
            for sid in dvizhok.STRATEGII}


def _povtor(r):
    poz = pozicii(_KUB, r, _PER.bumagi)
    return r, [km.pokazateli(_PER, poz, e) for e in range(3)]


def schitat(kub, per, processy=6, log=print):
    """Все повторы: список по исполнениям e (0, 1, 2) списков показателей {(sid, ключ): значение} длиной POVTOROV (по порядку повторов)."""
    global _KUB, _PER
    _KUB, _PER = kub, per
    with mp.get_context("fork").Pool(min(processy, 6)) as pool:
        got = dict(pool.imap_unordered(_povtor, range(POVTOROV), chunksize=4))
    log(f"  W13: {len(got)} повторов")
    return [[got[r][e] for r in range(POVTOROV)] for e in range(3)]


def kvantili(povtory):
    """Для одного исполнения: (медианы показателей, мера каждого повтора, словарь квантилей 5 % / 95 % Шарпа S1, S2 и меры)."""
    mediany = {k: float(np.median([z[k] for z in povtory])) for k in povtory[0]}
    mery = np.array([km.mera(km.otkloneniya(z)) for z in povtory])
    q = {}
    for nm, x in (("S1_sharpe", [z[("S1", "sharpe_izbytochnyj")] for z in povtory]), ("S2_sharpe", [z[("S2", "sharpe_izbytochnyj")] for z in povtory]), ("mera", mery)):
        q[f"{nm}_q05"], q[f"{nm}_q95"] = (float(np.quantile(x, p)) for p in (0.05, 0.95))
    return mediany, mery, q


def tablica_povtorov(po_ispolneniyam):
    """600 строк: повтор × исполнение — 12 показателей, корреляция, мера (для KRUG_2_protiv_sluchajnogo и проверки)."""
    from .tri_ispolneniya import ISPOLNENIYA
    rows = []
    for e, povtory in enumerate(po_ispolneniyam):
        for r, z in enumerate(povtory):
            row = {"povtor": r, "ispolnenie": ISPOLNENIYA[e]}
            row.update({f"{s}_{k}": z[(s, k)] for s in ("S1", "S2") for k in km.KL})
            row.update(korr_S1_S2=z[("S1/S2", "korrelyaciya")], mera_pct=km.mera(km.otkloneniya(z)))
            rows.append(row)
    return pd.DataFrame(rows)
