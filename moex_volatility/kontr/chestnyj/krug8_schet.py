"""K11: счёт круга 8 по кубу: выбор (стратегия × бумага × исполнение — задача пула, все годы и все виды сразу; кэш по задаче), позиции 2022–2025, показатели; U07 — 50 повторов.

Результат `schitat`: {(nomer, e): {"poz", "vybory": {(sid, t, год): выбор}, "zn", "dopusk": []}} — как у `krug5_schet.schitat`; у U07 `zn` — медианы повторов, плюс
"mery" (мера каждого повтора), "kvantili", "povtory" (показатели каждого повтора), "poz" = None. Сборка — `krug3_sborka.pozicija_goda` ('usr').
Процессов не больше 3: родитель + 2 рабочих (пул `fork`); кэш — `<kesh>/u8_<стратегия>_<бумага>_e<e>.pkl` (запись через временный файл).
"""
import multiprocessing as mp
import pickle
import time
from pathlib import Path

import numpy as np

from . import dvizhok, krug2_sluchajnyj, krug5_schet, krug8_pravila as pr, krug8_vybor as kv8, krug_mera, krug_schet, portfel_e
from .kub_chtenie import Kub

GODY = krug_schet.GODY
RABOCHIH = 2
_KUB = None
_KESH = None
_POISKI = None


def _zadacha(z):
    sid, t, e = z
    f = Path(_KESH) / f"u8_{sid}_{t}_e{e}.pkl"
    if f.exists():
        return z, pickle.loads(f.read_bytes())
    out = {g: kv8.vybory_kletki(_KUB, sid, t, g, e, _POISKI) for g in GODY}
    tmp = f.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(out))
    tmp.replace(f)
    return z, out


def vybory(papka_kuba, kesh, poiski, processy=RABOCHIH, log=print):
    """{(вид, e): {(sid, t, год): выбор}} для всех бумаг, стратегий, исполнений и лет периода."""
    global _KUB, _KESH, _POISKI
    _KUB, _KESH, _POISKI = Kub(papka_kuba), kesh, tuple(poiski)
    zad = [(sid, t, e) for e in range(3) for sid in dvizhok.STRATEGII for t in _KUB.bumagi()]
    out, t0 = {(p, e): {} for p in poiski for e in range(3)}, time.time()
    with mp.get_context("fork").Pool(min(processy, 2)) as pool:
        for i, ((sid, t, e), po_godam) in enumerate(pool.imap_unordered(_zadacha, zad), 1):
            for g, rs in po_godam.items():
                for p, r in rs.items():
                    out[(p, e)][(sid, t, g)] = r
            if i % 6 == 0 or i == len(zad):
                log(f"  выбор: {i}/{len(zad)} задач, {time.time() - t0:.0f} с")
    return out


def povtory_u07(kub, per, vyb, e, log=print):
    """Показатели каждого из 50 повторов U07 при исполнении e: список {(sid, ключ): значение}."""
    out = []
    for r in range(pr.POVTOROV_U07):
        sr = {k: {"ks": x["ks_povtorov"][r]} for k, x in vyb.items()}
        out.append(krug_mera.pokazateli(per, krug5_schet.pozicii_varianta(kub, sr), e))
    log(f"  U07 e={e}: {len(out)} повторов")
    return out


def schitat(papka_kuba, varianty, kesh, processy=RABOCHIH, log=print):
    """varianty — варианты карты (и якорь `YAKOR`); вид выбора — `v.kriterij`."""
    Path(kesh).mkdir(parents=True, exist_ok=True)
    vyb = vybory(papka_kuba, kesh, [v.kriterij for v in varianty], processy, log)
    kub = Kub(papka_kuba)
    per = portfel_e.Period(kub)
    res = {}
    for v in varianty:
        for e in range(3):
            vv = vyb[(v.kriterij, e)]
            if v.kriterij == "u07":
                pov = povtory_u07(kub, per, vv, e, log)
                med, mery, q = krug2_sluchajnyj.kvantili(pov)
                res[(v.nomer, e)] = {"poz": None, "vybory": vv, "zn": med, "mery": mery, "kvantili": q, "povtory": pov, "dopusk": []}
            else:
                poz = krug5_schet.pozicii_varianta(kub, vv)
                res[(v.nomer, e)] = {"poz": poz, "vybory": vv, "zn": krug_mera.pokazateli(per, poz, e), "dopusk": []}
        log("  " + v.nomer + ": " + " | ".join(f"e={e} S1 {res[(v.nomer, e)]['zn'][('S1', 'sharpe_izbytochnyj')]:.3f} / S2 {res[(v.nomer, e)]['zn'][('S2', 'sharpe_izbytochnyj')]:.3f}" for e in range(3)))
    return res, per, kub
