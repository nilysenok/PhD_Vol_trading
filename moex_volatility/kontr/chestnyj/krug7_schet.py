"""K11: счёт круга 7 по кубу: выбор (задача пула — стратегия × бумага × исполнение, все годы и все ключи по бумагам сразу; общий набор T06 — стратегия × исполнение; кэш по задаче),
позиции 2022–2025, показатели. Определения — KRUG_7_opredeleniya.md.

Результат `schitat`: {(nomer, e): {"poz", "vybory": {(sid, t, год): выбор}, "zn", "dopusk": []}} — как у `krug5_schet.schitat`. Ранжирование считается один раз на ключ (до наибольшего N),
наборы вариантов — префиксы (`krug7_vybor.srez`). Сборка — `krug3_sborka.pozicija_goda` ('usr' | 'golos'). «Один раз» (T05): выбор по окну до конца 2021, считается в год 2022 и держится на все годы.
Процессов не больше 3: два рабочих и родитель (пул `fork`); кэш — `<kesh>/t7_<стратегия>_<бумага|obsh>_e<e>_k<число ключей>.pkl`.
"""
import multiprocessing as mp
import pickle
import time
from pathlib import Path

import numpy as np

from . import dvizhok, krug3_sborka, krug7_karta as k7, krug7_vybor as kv7, krug_mera, krug_schet, portfel_e
from .kub_chtenie import Kub

GODY = krug_schet.GODY
RABOCHIH = 2
_KUB = None
_KESH = None
_KLYUCHI = None


def gody_vybora(kl):
    """Годы, в которые считается выбор: для «один раз» — год после конца окна (результат держится на все годы), иначе — все годы периода."""
    return (kl.okno[1] + 1,) if kl.okno[0] == "fiks" else GODY


def _po_godam(kl, f):
    gg = gody_vybora(kl)
    res = {g: f(g) for g in gg}
    return {g: res[gg[0]] for g in GODY} if len(gg) == 1 else res


def _zadacha(z):
    sid, t, e = z
    f = Path(_KESH) / f"t7_{sid}_{'obsh' if t is None else t}_e{e}_k{len(_KLYUCHI)}.pkl"
    if f.exists():
        return z, pickle.loads(f.read_bytes())
    out, bumagi = {}, _KUB.bumagi()
    for kl, nmax in _KLYUCHI.items():
        if kl.obshchie == (t is None):
            if t is None:
                po = _po_godam(kl, lambda g: kv7.vybor(_KUB, sid, None, g, e, kl, nmax, bumagi))
                out[kl] = {(tt, g): r for g, r in po.items() for tt in bumagi}
            else:
                out[kl] = {(t, g): r for g, r in _po_godam(kl, lambda g: kv7.vybor(_KUB, sid, t, g, e, kl, nmax)).items()}
    f.write_bytes(pickle.dumps(out))
    return z, out


def vybory(papka_kuba, kesh, klyuchi, processy=RABOCHIH, log=print):
    """{(ключ, e): {(sid, t, год): выбор наибольшего размера}} для всех бумаг, стратегий, исполнений и лет периода."""
    global _KUB, _KESH, _KLYUCHI
    _KUB, _KESH, _KLYUCHI = Kub(papka_kuba), kesh, dict(klyuchi)
    obshchie = any(kl.obshchie for kl in klyuchi)
    zad = [(sid, None, e) for e in range(3) for sid in dvizhok.STRATEGII] if obshchie else []
    zad += [(sid, t, e) for e in range(3) for sid in dvizhok.STRATEGII for t in _KUB.bumagi()]
    out, t0 = {(kl, e): {} for kl in klyuchi for e in range(3)}, time.time()
    with mp.get_context("fork").Pool(min(processy, RABOCHIH)) as pool:
        for i, ((sid, t, e), po_klyucham) in enumerate(pool.imap_unordered(_zadacha, zad), 1):
            for kl, rs in po_klyucham.items():
                out[(kl, e)].update({(sid, tt, g): r for (tt, g), r in rs.items()})
            if i % 6 == 0 or i == len(zad):
                log(f"  выбор: {i}/{len(zad)} задач, {time.time() - t0:.0f} с")
    return out


def pozicii_varianta(kub, vybory_v, sborka):
    """{sid: {t: позиции 2022–2025}} — год за годом из выборов клеток (среднее или голосование набора)."""
    return {sid: {t: np.concatenate([krug3_sborka.pozicija_goda(kub, sid, t, g, vybory_v[(sid, t, g)], sborka) for g in GODY]) for t in kub.bumagi()} for sid in dvizhok.STRATEGII}


def schitat(papka_kuba, varianty, kesh, processy=RABOCHIH, log=print):
    Path(kesh).mkdir(parents=True, exist_ok=True)
    vyb = vybory(papka_kuba, kesh, k7.klyuchi(varianty), processy, log)
    kub = Kub(papka_kuba)
    per = portfel_e.Period(kub)
    res = {}
    for v in varianty:
        for e in range(3):
            vv = {k: kv7.srez(r, v.n) for k, r in vyb[(v.klyuch, e)].items()}
            poz = pozicii_varianta(kub, vv, v.sborka)
            res[(v.nomer, e)] = {"poz": poz, "vybory": vv, "zn": krug_mera.pokazateli(per, poz, e), "dopusk": []}
        log("  " + v.nomer + ": " + " | ".join(f"e={e} S1 {res[(v.nomer, e)]['zn'][('S1', 'sharpe_izbytochnyj')]:.3f} / S2 {res[(v.nomer, e)]['zn'][('S2', 'sharpe_izbytochnyj')]:.3f}" for e in range(3)))
    return res, per, kub
