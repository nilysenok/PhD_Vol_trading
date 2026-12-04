"""K8: счёт карты 2 по кубу: выбор по ключам (параллельно, с кэшем), позиции 2022–2025, допуск бумаги (W11, W12), случайный контроль (W13), показатели.

Отличия от `krug_schet` (тот не меняется): общие виды (W06–W08) считаются по задаче «стратегия × год» на все 17 бумаг сразу, W08 возвращает выбор по каждой бумаге;
выбор можно считать за другие годы (2019–2021 для допуска; кэш с суффиксом `_g2019-2021`). Результат `schitat`: {(nomer, e): {"poz", "vybory", "zn", "dopusk"} или (W13) {"zn", "mery", "kvantili"}}.
"""
import multiprocessing as mp
import pickle
from pathlib import Path

from . import dvizhok, krug2_dopusk, krug2_sluchajnyj, krug_mera, krug_schet, krug_vybor, portfel_e
from .krug_varianty import POISKI_OBSHCHIE
from .kub_chtenie import Kub

GODY = krug_schet.GODY
_KUB = None


def _zadacha(z):
    klyuch, e, sid, t, gody = z
    okno, poisk = klyuch[0], klyuch[1]
    bumagi = _KUB.bumagi()
    obsh = poisk in POISKI_OBSHCHIE
    gg = (okno[1] + 1,) if okno[0] == "fiks" else gody                 # «один раз»: выбор по окну первого года использования
    tickery = bumagi if poisk == "szhatie" else [bumagi[0] if obsh else t]
    out = {}
    for tt in tickery:
        res = {g: krug_vybor.vybor(_KUB, klyuch, sid, tt, g, e, bumagi if obsh else None) for g in gg}
        out[tt] = {g: res[gg[0]] for g in gody} if okno[0] == "fiks" else res
    if obsh and poisk != "szhatie":                                    # общий выбор — один на все бумаги
        out = {tt: out[tickery[0]] for tt in bumagi}
    return sid, out


def _zadachi(klyuch, e, gody):
    if klyuch[1] in POISKI_OBSHCHIE:
        return [(klyuch, e, sid, None, (g,)) for sid in dvizhok.STRATEGII for g in gody]
    return [(klyuch, e, sid, t, tuple(gody)) for sid in dvizhok.STRATEGII for t in _KUB.bumagi()]


def vybory_klyucha(papka_kuba, klyuch, e, kesh, gody=GODY, processy=6, log=print):
    """{(sid, t, год): выбор} для ключа, исполнения и лет; кэш в каталоге kesh."""
    global _KUB
    _KUB = Kub(papka_kuba)
    suf = "" if tuple(gody) == tuple(GODY) else f"_g{gody[0]}-{gody[-1]}"
    f = Path(kesh) / f"vybor_{krug_schet.imya_klyucha(klyuch)}{suf}_e{e}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    out = {}
    with mp.get_context("fork").Pool(min(processy, 6)) as pool:
        for sid, po_bumagam in pool.imap_unordered(_zadacha, _zadachi(klyuch, e, gody)):
            for t, res in po_bumagam.items():
                out.update({(sid, t, g): r for g, r in res.items()})
    f.write_bytes(pickle.dumps(out))
    log(f"  выбор {krug_schet.imya_klyucha(klyuch)}{suf} e={e}: {len(out)} клеток")
    return out


def schitat(papka_kuba, varianty, kesh, processy=6, log=print):
    kub = Kub(papka_kuba)
    per = portfel_e.Period(kub)
    res, w13 = {}, None
    for v in varianty:
        if v.poisk == "sluchajnye":
            w13 = w13 or krug2_sluchajnyj.schitat(kub, per, processy, log)
            for e in range(3):
                med, mery, q = krug2_sluchajnyj.kvantili(w13[e])
                res[(v.nomer, e)] = {"poz": None, "vybory": None, "zn": med, "mery": mery, "kvantili": q, "povtory": w13[e], "dopusk": []}
            continue
        for e in range(3):
            vyb = vybory_klyucha(papka_kuba, v.klyuch_vybora, e, kesh, GODY, processy, log)
            poz, dop = krug_schet.pozicii_varianta(kub, v, vyb), []
            if v.dopusk:
                vse = {**vyb, **vybory_klyucha(papka_kuba, v.klyuch_vybora, e, kesh, krug2_dopusk.GODY_DOP, processy, log)}
                poz, dop = krug2_dopusk.primenit(kub, per, v, poz, lambda sid, t, y: vse[(sid, t, y)], e)
            res[(v.nomer, e)] = {"poz": poz, "vybory": vyb, "zn": krug_mera.pokazateli(per, poz, e), "dopusk": dop}
        log("  " + v.nomer + ": " + " | ".join(f"e={e} S1 {res[(v.nomer, e)]['zn'][('S1', 'sharpe_izbytochnyj')]:.3f} / S2 {res[(v.nomer, e)]['zn'][('S2', 'sharpe_izbytochnyj')]:.3f}" for e in range(3)))
    return res, per, kub
