"""Ц18б: поле `portfel` — портфель описаний (C_KONTRAKT_DOP6.md, разделы 1 и 2).

`portfel` = [замена_1, …, замена_K], K = 2…20, доля участника 1/K. Участник = база (описание без `portfel` и `razmer`)
с заменой полей верхнего уровня; `razmer` участника = 1. Здесь: канон поля (`kanon`), описания участников (`uchastniki`),
чистая сумма частей (`slozhit`) и счёт участников через переданный `odin` (`schitat`; без импорта движка).
"""
from __future__ import annotations

import hashlib
import importlib
import json

import numpy as np
import pandas as pd

import c_ispolnenie as I
import c_variant as V

ZAPRET_V_ZAMENE = frozenset({"v", "strategiya", "tf", "razmer", "portfel", "vybor", "dopusk_bumagi", "predel_ubytka_dnya_pct"})
ZAPRET_U_BAZY = ("vybor", "dopusk_bumagi", "predel_ubytka_dnya_pct")
K_MIN, K_MAX = 2, 20


def hash_kanona(kanon: dict) -> str:
    """Тот же sha256 канона, что у `c_variant.hash_opisaniya` (для уже нормализованного описания)."""
    tekst = json.dumps(kanon, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(tekst.encode()).hexdigest()[:16]


def _baza_syraya(opisanie: dict) -> dict:
    return {k: v for k, v in opisanie.items() if k not in ("portfel", "razmer")}


def _proverit_zameny(zameny, kanon_bazy: dict) -> None:
    if not isinstance(zameny, list):
        raise V.OtkazVarianta(f"portfel: нужен список замен, получено {type(zameny).__name__}")
    if not K_MIN <= len(zameny) <= K_MAX:
        raise V.OtkazVarianta(f"portfel: участников {K_MIN}…{K_MAX}, получено {len(zameny)}")
    for pole in ZAPRET_U_BAZY:
        if kanon_bazy.get(pole) is not None:
            raise V.OtkazVarianta(f"portfel: у базы {pole} не допускается")
    for z in zameny:
        if not isinstance(z, dict):
            raise V.OtkazVarianta(f"portfel: замена — словарь, получено {z!r}")
        zapret = sorted(set(z) & ZAPRET_V_ZAMENE)
        if zapret:
            raise V.OtkazVarianta(f"portfel: поля {zapret} в замене менять нельзя")


def _uchastniki(baza: dict, zameny: list, normalizovat) -> list:
    res = [normalizovat({**baza, **z}) for z in zameny]
    for ok in res:
        if ok["storony"] != "long" or (ok.get("vtoroe") and ok["vtoroe"]["opisanie"]["storony"] != "long"):
            raise V.OtkazVarianta("portfel: storony должно быть 'long' у каждого участника")
    if len({hash_kanona(ok) for ok in res}) != len(res):
        raise V.OtkazVarianta("portfel: два участника с одинаковым описанием")
    return res


def kanon(opisanie: dict, kanon_bazy: dict, normalizovat) -> list:
    """Канон поля: замены — только отличия участника от канона базы, упорядочены по строке JSON замены."""
    zameny = opisanie["portfel"]
    _proverit_zameny(zameny, kanon_bazy)
    uch = _uchastniki(_baza_syraya(opisanie), zameny, normalizovat)
    res = []
    for ok in uch:
        res.append({p: ok.get(p) for p in set(ok) | set(kanon_bazy) if ok.get(p) != kanon_bazy.get(p)})
    return sorted(res, key=lambda z: json.dumps(z, sort_keys=True, ensure_ascii=False, separators=(",", ":")))


def uchastniki(op: dict) -> list:
    """Канон (или описание) с `portfel` → описания участников (в порядке канона), `razmer` каждого = 1."""
    k = V.normalizovat(op)
    if k.get("portfel") is None:
        raise V.OtkazVarianta("uchastniki: у описания нет поля portfel")
    return [V.normalizovat({**_baza_syraya(k), **z}) for z in k["portfel"]]


def _zhurnal(chasti: list, razmer: float) -> pd.DataFrame:
    kusky = []
    for _, sd, _, _ in chasti:
        sd = sd.copy()
        sd["ves"] = sd["ves"] * (razmer / len(chasti))
        sd["rezultat"] = sd["rezultat"] * (razmer / len(chasti))
        kusky.append(sd)
    neplohie = [s for s in kusky if len(s)]
    if not neplohie:
        return kusky[0]
    sd = pd.concat(neplohie, ignore_index=True)
    return sd.sort_values(["vhod", "ticker"], kind="stable").reset_index(drop=True)


def slozhit(chasti: list, razmer: float):
    """`chasti` — список `(poz_k, sdelki_k, tablica_k, hash_k)` (участники при размере 1) → `(poz, sdelki, sluzhebnoe)`.

    poz[t] = razmer · Σ_k (1/K) · poz_k[t]; журнал — строки участников с `ves` и `rezultat` × razmer/K;
    `vzaimozachet` = 0,0005 · Σ_t (Σ_k |Δ(razmer · poz_k/K)| − |Δpoz|) по всем бумагам (комиссия, снятая взаимозачётом)."""
    if not chasti:
        raise V.OtkazVarianta("slozhit: нет участников")
    K, dolya = len(chasti), 1.0 / len(chasti)
    bumagi = list(chasti[0][0])
    if any(set(c[0]) != set(bumagi) for c in chasti):
        raise V.OtkazVarianta("slozhit: у участников разные наборы бумаг")
    poz, vzaimozachet = {}, 0.0
    for t in bumagi:
        summa, otdelno = np.zeros(len(chasti[0][0][t])), 0.0
        for poz_k, _, _, _ in chasti:
            summa = summa + dolya * poz_k[t]
            otdelno += float(np.abs(np.diff(razmer * (dolya * poz_k[t]), prepend=0.0)).sum())
        poz[t] = razmer * summa
        vzaimozachet += otdelno - float(np.abs(np.diff(poz[t], prepend=0.0)).sum())
    sluzhebnoe = {"portfel": [{"hash": h, "dolya": dolya, "sdelok": len(sd), "otbor_bumag": tab} for _, sd, tab, h in chasti],
                  "vzaimozachet": I.KOMISSIYA * vzaimozachet}
    return poz, _zhurnal(chasti, razmer), sluzhebnoe


def schitat(rynok: dict, op: dict, odin):
    """Каждый участник — полным путём `odin(rynok, op_k) -> (poz, sdelki, tablica)`, затем `slozhit`. `op` — канон с `portfel`."""
    uch = uchastniki(op)
    chasti = [(*odin(rynok, ok), hash_kanona(ok)) for ok in uch]
    poz, sdelki, sluzhebnoe = slozhit(chasti, op["razmer"])
    vyn = importlib.import_module("c_dvizhok")._vynuzhdennye
    sluzhebnoe["vynuzhdennyh_perenosov"] = sum(
        vyn(sd, ok["vremya_vyhoda"] if ok["derzhat_dnej"] else None) for (_, sd, _, _), ok in zip(chasti, uch))
    return poz, sdelki, sluzhebnoe


if __name__ == "__main__":
    a = {"strategiya": "S5", "storony": "long", "portfel": [{}, {"filtr_obem": 2.0}]}
    k = V.normalizovat(a)
    assert V.normalizovat(k) == k and len(uchastniki(a)) == 2 and {} in k["portfel"]
    print("c_portfel: самопроверка пройдена", V.hash_opisaniya(a))
