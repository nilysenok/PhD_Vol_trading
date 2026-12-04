"""K7: счёт карты вариантов по кубу: выбор по ключам (параллельно, с кэшем), позиции периода 2022–2025 по вариантам и исполнениям, показатели.

Выбор считается один раз на ключ `Variant.klyuch_vybora` и исполнение; кэш — `<out>/vybor_<ключ>_e<e>.pkl` (ключ записан в имени файла).
Результат `schitat`: {(nomer, e): {"poz": {sid: {t: позиции}}, "vybory": {(sid, t, год): выбор} | None, "zn": показатели}}.
"""
import multiprocessing as mp
import pickle
from pathlib import Path

from . import dvizhok, krug_mera, krug_sborka, krug_vybor, portfel_e
from .kub_chtenie import Kub

GODY = (2022, 2023, 2024, 2025)
_KUB = None


def imya_klyucha(k):
    okno, poisk, kriterij, ic, filtr = k
    return f"{poisk}_{'-'.join(map(str, okno))}_{kriterij}_ic{ic}_f{int(filtr)}"


def _zadacha(z):
    klyuch, e, sid, t = z
    okno = klyuch[0]
    gody = (okno[1] + 1,) if okno[0] == "fiks" else GODY      # «один раз»: выбор считается по окну первого года использования
    bumagi = _KUB.bumagi() if klyuch[1] == "obshchie" else None
    res = {g: krug_vybor.vybor(_KUB, klyuch, sid, t or _KUB.bumagi()[0], g, e, bumagi) for g in gody}
    if okno[0] == "fiks":
        res = {g: res[gody[0]] for g in GODY}
    return klyuch, e, sid, t, res


def _zadachi(klyuch, e):
    obsh = klyuch[1] == "obshchie"
    return [(klyuch, e, sid, None if obsh else t) for sid in dvizhok.STRATEGII for t in ([None] if obsh else _KUB.bumagi())]


def vybory_klyucha(papka_kuba, klyuch, e, kesh, processy=6, log=print):
    """{(sid, t, год): выбор} для ключа и исполнения; кэш в каталоге kesh."""
    global _KUB
    _KUB = Kub(papka_kuba)
    f = Path(kesh) / f"vybor_{imya_klyucha(klyuch)}_e{e}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    out = {}
    with mp.get_context("fork").Pool(min(processy, 6)) as pool:
        for _, _, sid, t, res in pool.imap_unordered(_zadacha, _zadachi(klyuch, e)):
            for tt in ([t] if t else _KUB.bumagi()):
                out.update({(sid, tt, g): r for g, r in res.items()})
    f.write_bytes(pickle.dumps(out))
    log(f"  выбор {imya_klyucha(klyuch)} e={e}: {len(out)} клеток")
    return out


def _vsya_setka(z):
    nomer, sborka, sid, t = z
    return nomer, sid, t, krug_sborka.pozicii_perioda_vsej_setki(_KUB, sid, t, sborka)


def pozicii_bez_otbora(papka_kuba, v, processy=6):
    """Позиции вариантов V17/V18 (вся сетка): {sid: {t: массив}}; от исполнения не зависят."""
    global _KUB
    _KUB = Kub(papka_kuba)
    zad = [(v.nomer, v.sborka, sid, t) for sid in dvizhok.STRATEGII for t in _KUB.bumagi()]
    out = {sid: {} for sid in dvizhok.STRATEGII}
    with mp.get_context("fork").Pool(min(processy, 6)) as pool:
        for _, sid, t, p in pool.imap_unordered(_vsya_setka, zad):
            out[sid][t] = p
    return out


def pozicii_varianta(kub, v, vybory):
    """{sid: {t: позиции периода}} варианта v по выборам {(sid, t, год): выбор}."""
    out = {}
    for sid in dvizhok.STRATEGII:
        out[sid] = {t: krug_sborka.pozicii_perioda(kub, sid, t, v, {g: vybory[(sid, t, g)] for g in GODY}) for t in kub.bumagi()}
    return out


def schitat(papka_kuba, varianty, kesh, processy=6, log=print):
    kub = Kub(papka_kuba)
    per = portfel_e.Period(kub)
    res, bez = {}, {}
    for v in varianty:
        for e in range(3):
            if v.poisk == "nichego":
                bez[v.nomer] = bez.get(v.nomer) or pozicii_bez_otbora(papka_kuba, v, processy)
                poz, vyb = bez[v.nomer], None
            else:
                vyb = vybory_klyucha(papka_kuba, v.klyuch_vybora, e, kesh, processy, log)
                poz = pozicii_varianta(kub, v, vyb)
            res[(v.nomer, e)] = {"poz": poz, "vybory": vyb, "zn": krug_mera.pokazateli(per, poz, e)}
            log(f"  {v.nomer} e={e}: Шарп S1 {res[(v.nomer, e)]['zn'][('S1', 'sharpe_izbytochnyj')]:.4f} / S2 {res[(v.nomer, e)]['zn'][('S2', 'sharpe_izbytochnyj')]:.4f}")
    return res, per, kub
