"""K10: счёт круга 4 по кубу: выбор по ключам (параллельно, с кэшем), позиции 2022–2025 (усреднение блоками), показатели.

Результат `schitat`: {(nomer, e): {"poz", "vybory", "zn", "dopusk": []}} — как у `krug3_schet`. Выбор считается один раз на ключ и исполнение.
Общий вид (Y08) считается по задаче «стратегия × год» на все 17 бумаг сразу; «один раз» (Y07) — по окну первого года использования. Кэш — `<out>/vybor4_<ключ>_e<e>.pkl`.
"""
import multiprocessing as mp
import pickle
from pathlib import Path

import numpy as np

from . import dvizhok, krug3_sborka, krug4_vybor, krug_mera, krug_schet, portfel_e
from .kub_chtenie import Kub

GODY = krug_schet.GODY
RABOCHIH = 2                                   # процессов ≤ 3: два рабочих и родитель (ждёт результатов)
_KUB = None


def _zadacha(z):
    klyuch, e, sid, t, gody = z
    okno, poisk = klyuch[0], klyuch[1]
    bumagi = _KUB.bumagi()
    gg = (okno[1] + 1,) if okno[0] == "fiks" else gody                 # «один раз»: выбор по окну первого года использования
    res = {g: krug4_vybor.vybor(_KUB, klyuch, sid, t or bumagi[0], g, e, bumagi if poisk == "obshchie_n" else None) for g in gg}
    if okno[0] == "fiks":
        res = {g: res[gg[0]] for g in gody}
    return sid, t, res


def _zadachi(klyuch, e):
    if klyuch[1] == "obshchie_n":                                      # общий выбор: одна задача на (стратегия, год), один набор на все бумаги
        return [(klyuch, e, sid, None, (g,)) for sid in dvizhok.STRATEGII for g in GODY]
    return [(klyuch, e, sid, t, GODY) for sid in dvizhok.STRATEGII for t in _KUB.bumagi()]


def vybory_klyucha(papka_kuba, klyuch, e, kesh, processy=RABOCHIH, log=print):
    """{(sid, t, год): выбор} для ключа и исполнения; кэш в каталоге kesh."""
    global _KUB
    _KUB = Kub(papka_kuba)
    f = Path(kesh) / f"vybor4_{krug_schet.imya_klyucha(klyuch)}_e{e}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    out = {}
    with mp.get_context("fork").Pool(min(processy, 3)) as pool:
        for sid, t, res in pool.imap_unordered(_zadacha, _zadachi(klyuch, e)):
            for tt in ([t] if t else _KUB.bumagi()):
                out.update({(sid, tt, g): r for g, r in res.items()})
    f.write_bytes(pickle.dumps(out))
    log(f"  выбор {krug_schet.imya_klyucha(klyuch)} e={e}: {len(out)} клеток")
    return out


def pozicii_varianta(kub, vybory):
    """{sid: {t: позиции 2022–2025}}: усреднение по набору каждого года (`krug3_sborka.pozicija_goda`, блоками по 2048 комбинаций)."""
    return {sid: {t: np.concatenate([krug3_sborka.pozicija_goda(kub, sid, t, g, vybory[(sid, t, g)], "usr") for g in GODY]) for t in kub.bumagi()} for sid in dvizhok.STRATEGII}


def schitat(papka_kuba, varianty, kesh, processy=RABOCHIH, log=print):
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
