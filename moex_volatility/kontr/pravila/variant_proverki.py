"""K36 (K38: + `otbor.oborot`, `razryv_otkr.otn_10`): проверка и хэш полей блока `dop` варианта — вынесено из `variant.py` (файл кода ≤ 500 строк).

`proverit_dop` — допуски `dop.*` (прежние `rezhim_vol_*`, `serija` без изменений; новые `ibs`, `shirota`); `ochistit` — убирает из описания варианта (и хэша) новые поля со значением `null`,
чтобы хэши прежних вариантов не менялись: `dop.obem_z`, `dop.ibs`, `dop.shirota`, `razryv_otkr.maks`, `razryv_otkr.stop`.
"""
from . import ibs, kalendar, limit, maks_pozicij, obshchee_k54 as ok54, shirota, sobytie, ves

s_faylom = ok54.s_faylom        # K54: хэш файла фактов запрета коротких для блоков `polosa_chas`, `polosa_den` (`variant.hesh`)

NULEVYE_DOP = ("obem_z", "ibs", "shirota", "sobytie")
NULEVYE_RAZRYV = ("maks", "stop", "maks_signalov", "otnositelno_indeksa", "otn_10", "vnutri", "podtverzhdenie", "obem_otkr", "vchera", "vchera_sigma", "ili", "limit", "pereryv", "bez_otsechki", "zapret_korotkih", "porog_storon", "filtr_dlinnyh", "uderzhanie_dnej", "vtoroj_den", "maks_signalov_storony", "cel_storon", "povtor", "cel_posle", "oborot_rang", "mediana_maks", "dolya_oborota", "za_diapazon", "porog_likvid", "rynok_bar1", "pered", "zapas_do_celi", "cel2", "otbor_po_itogu", "pauza_bumagi", "porog_sigma", "cel_sigma", "otrasl_odin", "vchera_obem", "sklonnost", "bez_bumag", "filtr_korotkih", "dobor", "tolpa")     # K61: + dobor, tolpa; K60: + sklonnost, bez_bumag, filtr_korotkih; K59: + otrasl_odin, vchera_obem; K58: + porog_sigma, cel_sigma; K57: + otbor_po_itogu, pauza_bumagi; K56: + cel2; K55: + rynok_bar1, pered, zapas_do_celi; K54: + porog_likvid; K53: + dolya_oborota, za_diapazon; K51: + cel_posle, oborot_rang, mediana_maks; K50: + maks_signalov_storony, cel_storon, povtor; K49: +uderzhanie_dnej, vtoroj_den; K41: + vnutri; K42: + podtverzhdenie; K44: + obem_otkr, vchera, vchera_sigma; K46: + ili; K47: + limit, pereryv, bez_otsechki; K48: + zapret_korotkih, porog_storon, filtr_dlinnyh
NULEVYE_IMPULS = ("maks_signalov",)                           # K39
DOPUSTIMO = {**limit.DOPUSTIMO, **sobytie.DOPUSTIMO, **ves.DOPUSTIMO, **maks_pozicij.DOPUSTIMO}      # K37, K39, K41: описания новых полей (подмешиваются в `variant.DOPUSTIMO`)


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
    (ok54.proverit_ves if ok54.blok(p) is not None else ves.proverit)(p, imya, v)           # K39: `ves` — поле набора правил; K54: у блоков `polosa_chas`, `polosa_den` — своя проверка (`ves.py` блоков не знает)
    maks_pozicij.proverit(p, imya, v)  # K41: `maks_pozicij` — поле набора правил
    v(p.napravleniya != "korotkie" or p.razryv_otkr is not None, f"{imya}.napravleniya: korotkie только при блоке razryv_otkr")      # K47


def proverit_variant(variant, v):
    """K47: проверки на уровне карточки (`bez_otsechki` требует `dividendy = true`)."""
    kalendar.proverit_dividendy(variant, v)


def ochistit(d):
    """Описание варианта без новых полей со значением `null` (на месте и возвращает d)."""
    for s in ("S1", "S2"):
        dop, blok = d[s]["dop"], d[s].get("razryv_otkr")
        if d[s].get("vhod_limit", 0) is None:                         # K37
            del d[s]["vhod_limit"]
        if d[s]["otbor"].get("oborot", 0) is None:                    # K38
            del d[s]["otbor"]["oborot"]
        for k in ("ves", "maks_pozicij"):                             # K39, K41
            if d[s].get(k, 0) is None:
                del d[s][k]
        for k in ("po_sile", "storony", "na_den", "posle", "po_sigme", "tormoz") if d[s].get("ves") else ():   # K49, K51, K56, K57, K59
            if d[s]["ves"].get(k, 0) is None:
                del d[s]["ves"][k]
        for k in NULEVYE_IMPULS if d[s].get("impuls") else ():        # K39
            if d[s]["impuls"].get(k, 0) is None:
                del d[s]["impuls"][k]
        for k in NULEVYE_DOP:
            if dop.get(k, 0) is None:
                del dop[k]
        for k in NULEVYE_RAZRYV if blok else ():
            if blok.get(k, 0) is None:
                del blok[k]
        if blok and blok.get("ili") and blok["ili"].get("porog_storon", 0) is None:       # K53: `ili.porog_storon` = null в хэш не входит
            del blok["ili"]["porog_storon"]
    return d
