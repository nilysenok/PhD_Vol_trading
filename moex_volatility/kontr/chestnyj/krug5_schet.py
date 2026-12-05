"""K10: счёт круга 5 по кубу: выбор (стратегия × бумага × исполнение — задача пула, все годы и все критерии сразу, общие дневные проходы Z01/Z02; кэш по задаче), позиции 2022–2025, показатели.

Результат `schitat`: {(nomer, e): {"poz", "vybory": {(sid, t, год): выбор}, "zn", "dopusk": []}} — как у `krug3_schet.schitat`. Сборка — `krug3_sborka.pozicija_goda` ('usr').
Процессов не больше 3 (пул `fork`); кэш — `<kesh>/z5_<стратегия>_<бумага>_e<e>_<число критериев>.pkl`.
"""
import multiprocessing as mp
import pickle
import time
from pathlib import Path

import numpy as np

from . import dvizhok, krug3_sborka, krug5_vybor, krug_mera, krug_schet, portfel_e
from .kub_chtenie import Kub

GODY = krug_schet.GODY
_KUB = None
_KESH = None
_KRITERII = None


def _zadacha(z):
    sid, t, e = z
    f = Path(_KESH) / f"z5_{sid}_{t}_e{e}_{len(_KRITERII)}.pkl"
    if f.exists():
        return z, pickle.loads(f.read_bytes())
    out = {g: krug5_vybor.vybory_kletki(_KUB, sid, t, g, e, _KRITERII) for g in GODY}
    f.write_bytes(pickle.dumps(out))
    return z, out


def vybory(papka_kuba, kesh, kriterii, processy=3, log=print):
    """{(kriterij, e): {(sid, t, год): выбор}} для всех бумаг, стратегий, исполнений и лет периода."""
    global _KUB, _KESH, _KRITERII
    _KUB, _KESH, _KRITERII = Kub(papka_kuba), kesh, tuple(kriterii)
    zad = [(sid, t, e) for e in range(3) for sid in dvizhok.STRATEGII for t in _KUB.bumagi()]
    out, t0 = {(k, e): {} for k in kriterii for e in range(3)}, time.time()
    with mp.get_context("fork").Pool(min(processy, 3)) as pool:
        for i, ((sid, t, e), po_godam) in enumerate(pool.imap_unordered(_zadacha, zad), 1):
            for g, rs in po_godam.items():
                for k, r in rs.items():
                    out[(k, e)][(sid, t, g)] = r
            if i % 6 == 0 or i == len(zad):
                log(f"  выбор: {i}/{len(zad)} задач, {time.time() - t0:.0f} с")
    return out


def pozicii_varianta(kub, kriterij_vybory):
    """{sid: {t: позиции 2022–2025}} — год за годом из выборов клеток (среднее позиций набора)."""
    return {sid: {t: np.concatenate([krug3_sborka.pozicija_goda(kub, sid, t, g, kriterij_vybory[(sid, t, g)], "usr") for g in GODY]) for t in kub.bumagi()}
            for sid in dvizhok.STRATEGII}


def schitat(papka_kuba, varianty, kesh, processy=3, log=print):
    Path(kesh).mkdir(parents=True, exist_ok=True)
    vyb = vybory(papka_kuba, kesh, [v.kriterij for v in varianty], processy, log)
    kub = Kub(papka_kuba)
    per = portfel_e.Period(kub)
    res = {}
    for v in varianty:
        for e in range(3):
            poz = pozicii_varianta(kub, vyb[(v.kriterij, e)])
            res[(v.nomer, e)] = {"poz": poz, "vybory": vyb[(v.kriterij, e)], "zn": krug_mera.pokazateli(per, poz, e), "dopusk": []}
        log("  " + v.nomer + ": " + " | ".join(f"e={e} S1 {res[(v.nomer, e)]['zn'][('S1', 'sharpe_izbytochnyj')]:.3f} / S2 {res[(v.nomer, e)]['zn'][('S2', 'sharpe_izbytochnyj')]:.3f}" for e in range(3)))
    return res, per, kub
