"""K10, круг 6: счёт карты 6 по кубу — выбор по ключам (параллельно, с кэшем), позиции 2022–2025 (усреднение), показатели.

Результат `schitat`: {(nomer, e): {"poz", "vybory", "zn", "dopusk": []}}. Кэш выбора — `<kesh>/vybor6_<поиск>_e<e>.pkl`. Общие виды (Q01, Q04) считаются задачей «стратегия × год»
на все 17 бумаг сразу; остальные — «стратегия × бумага» на все четыре года. Процессов не больше 3.
"""
import multiprocessing as mp
import pickle
from pathlib import Path

import numpy as np

from . import dvizhok, krug3_sborka, krug6_vybor as kv6, krug_mera, krug_schet, portfel_e
from .krug6_varianty import POISKI_OBSHCHIE
from .kub_chtenie import Kub

GODY = krug_schet.GODY
MAX_PROCESSOV = 3
_KUB = None


def _zadacha(z):
    klyuch, e, sid, t, god = z
    bumagi = _KUB.bumagi()
    if klyuch[1] in POISKI_OBSHCHIE:
        return {(sid, tt, god): r for tt, r in kv6.obshchij(_KUB, klyuch, sid, bumagi, god, e).items()}
    return {(sid, t, g): kv6.vybor(_KUB, klyuch, sid, t, g, e, bumagi) for g in GODY}


def _zadachi(klyuch, e):
    if klyuch[1] in POISKI_OBSHCHIE:
        return [(klyuch, e, sid, None, g) for sid in dvizhok.STRATEGII for g in GODY]
    return [(klyuch, e, sid, t, None) for sid in dvizhok.STRATEGII for t in _KUB.bumagi()]


def vybory_klyucha(papka_kuba, klyuch, e, kesh, processy=MAX_PROCESSOV, log=print):
    """{(sid, t, год): выбор} для ключа и исполнения; кэш в каталоге kesh."""
    global _KUB
    _KUB = Kub(papka_kuba)
    f = Path(kesh) / f"vybor6_{klyuch[1]}_e{e}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    out = {}
    with mp.get_context("fork").Pool(min(processy, MAX_PROCESSOV)) as pool:
        for chast in pool.imap_unordered(_zadacha, _zadachi(klyuch, e)):
            out.update(chast)
    f.write_bytes(pickle.dumps(out))
    log(f"  выбор {klyuch[1]} e={e}: {len(out)} клеток")
    return out


def pozicii_varianta(kub, vybory):
    """{sid: {t: позиции 2022–2025}}: усреднение набора каждого года (`krug3_sborka.pozicija_goda`, блоками по строкам куба)."""
    return {sid: {t: np.concatenate([krug3_sborka.pozicija_goda(kub, sid, t, g, vybory[(sid, t, g)], "usr") for g in GODY]) for t in kub.bumagi()} for sid in dvizhok.STRATEGII}


def schitat(papka_kuba, varianty, kesh, processy=MAX_PROCESSOV, log=print):
    kub = Kub(papka_kuba)
    per = portfel_e.Period(kub)
    res = {}
    for v in varianty:
        for e in range(3):
            vyb = vybory_klyucha(papka_kuba, v.klyuch_vybora, e, kesh, processy, log)
            poz = pozicii_varianta(kub, vyb)
            res[(v.nomer, e)] = {"poz": poz, "vybory": vyb, "zn": krug_mera.pokazateli(per, poz, e), "dopusk": []}
        log("  " + v.nomer + ": " + " | ".join(f"e={e} S1 {res[(v.nomer, e)]['zn'][('S1', 'sharpe_izbytochnyj')]:.3f} / S2 {res[(v.nomer, e)]['zn'][('S2', 'sharpe_izbytochnyj')]:.3f}" for e in range(3)))
    return res, per, kub
