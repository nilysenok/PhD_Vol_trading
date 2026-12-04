"""K9: счёт карты 3 по кубу: выбор по ключам (`krug2_schet.vybory_klyucha`: параллельно, с кэшем), позиции 2022–2025 (`krug3_sborka`), показатели.

Результат `schitat`: {(nomer, e): {"poz", "vybory", "zn", "dopusk": []}}. Выбор считается один раз на ключ и исполнение (X01/X02, X06/X07, X08–X10 делят выбор).
"""
from . import krug2_schet, krug3_sborka, krug_mera, portfel_e
from .kub_chtenie import Kub


def schitat(papka_kuba, varianty, kesh, processy=6, log=print):
    kub = Kub(papka_kuba)
    per = portfel_e.Period(kub)
    res = {}
    for v in varianty:
        for e in range(3):
            vyb = krug2_schet.vybory_klyucha(papka_kuba, v.klyuch_vybora, e, kesh, krug2_schet.GODY, processy, log)
            poz = krug3_sborka.pozicii_varianta(kub, v, vyb)
            res[(v.nomer, e)] = {"poz": poz, "vybory": vyb, "zn": krug_mera.pokazateli(per, poz, e), "dopusk": []}
        log("  " + v.nomer + ": " + " | ".join(f"e={e} S1 {res[(v.nomer, e)]['zn'][('S1', 'sharpe_izbytochnyj')]:.3f} / S2 {res[(v.nomer, e)]['zn'][('S2', 'sharpe_izbytochnyj')]:.3f}" for e in range(3)))
    return res, per, kub
