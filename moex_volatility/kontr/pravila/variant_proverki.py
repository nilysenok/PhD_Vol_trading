"""K36 (K38: + `otbor.oborot`, `razryv_otkr.otn_10`): проверка и хэш полей блока `dop` варианта — вынесено из `variant.py` (файл кода ≤ 500 строк).

`proverit_dop` — допуски `dop.*` (прежние `rezhim_vol_*`, `serija` без изменений; новые `ibs`, `shirota`); `ochistit` — убирает из описания варианта (и хэша) новые поля со значением `null`,
чтобы хэши прежних вариантов не менялись: `dop.obem_z`, `dop.ibs`, `dop.shirota`, `razryv_otkr.maks`, `razryv_otkr.stop`.
"""
from . import ibs, limit, shirota, sobytie

NULEVYE_DOP = ("obem_z", "ibs", "shirota", "sobytie")
NULEVYE_RAZRYV = ("maks", "stop", "maks_signalov", "otnositelno_indeksa", "otn_10")
DOPUSTIMO = {**limit.DOPUSTIMO, **sobytie.DOPUSTIMO}      # K37: описания новых полей `vhod_limit.*`, `dop.sobytie.*` (подмешиваются в `variant.DOPUSTIMO`)


def proverit_dop(p, imya, v):
    """Допуски `dop.rezhim_vol_max`, `rezhim_vol_min`, `serija`, `ibs`, `shirota`; v(условие, сообщение) бросает VariantOshibka."""
    d = p.dop
    v(d.rezhim_vol_max is None or d.rezhim_vol_max > 0, f"{imya}.dop.rezhim_vol_max")
    v(d.rezhim_vol_min is None or d.rezhim_vol_min > 0, f"{imya}.dop.rezhim_vol_min")
    if d.serija is not None:
        v(2 <= d.serija.n <= 20, f"{imya}.dop.serija.n: {d.serija.n} вне 2..20")
        v(1 <= d.serija.k <= d.serija.n, f"{imya}.dop.serija.k: {d.serija.k} вне 1..{d.serija.n}")
    ibs.proverit(p, imya, v)
    shirota.proverit(p, imya, v)
    sobytie.proverit(p, imya, v)       # K37
    limit.proverit(p, imya, v)         # K37: `vhod_limit` — поле набора правил, допуски проверяются здесь же


def ochistit(d):
    """Описание варианта без новых полей со значением `null` (на месте и возвращает d)."""
    for s in ("S1", "S2"):
        dop, blok = d[s]["dop"], d[s].get("razryv_otkr")
        if d[s].get("vhod_limit", 0) is None:                         # K37
            del d[s]["vhod_limit"]
        if d[s]["otbor"].get("oborot", 0) is None:                    # K38
            del d[s]["otbor"]["oborot"]
        for k in NULEVYE_DOP:
            if dop.get(k, 0) is None:
                del dop[k]
        for k in NULEVYE_RAZRYV if blok else ():
            if blok.get(k, 0) is None:
                del blok[k]
    return d
