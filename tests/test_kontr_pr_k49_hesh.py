"""K49: хэши вариантов кругов 1–32 равны записанным в таблицах; новые поля `ves.po_sile`, `razryv_otkr.uderzhanie_dnej`, `razryv_otkr.vtoroj_den` в хэш входят при значении и не входят при `null`;
запись `ves` без `mnozhitel` (1) и с `mnozhitel` = 1 — один и тот же вариант."""
import copy
import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest

from moex_volatility.kontr.pravila import krug, variant

VAR = Path(krug.VARIANTY)
DOC = VAR.parent
MAKS = {"mnozhitel": 2.0, "po_sile": {"maks": 1.5}}


def karta(imya="AJ01"):
    return json.loads((VAR / f"{imya}.json").read_text(encoding="utf-8"))


def izm(d, sid="S1", blok=None, **verh):
    d = copy.deepcopy(d)
    d[sid]["razryv_otkr"].update(blok or {})
    d[sid].update(verh)
    return d


def h(d):
    return variant.hesh(variant.iz_slovarya(d))


def test_hesh_variantov_kartochek_1_32_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 33):
        kart = json.loads((VAR / f"KARTOCHKA_{n}.json").read_text(encoding="utf-8"))
        zapisano = pd.read_csv(DOC / f"KRUG_{n}.csv").groupby("variant")["hesh_varianta"].agg(lambda s: set(s))
        for i in kart["varianty"]:
            if "sborka" in json.loads((VAR / f"{i}.json").read_text(encoding="utf-8")):
                continue
            v = variant.zagruzit(VAR / f"{i}.json")
            if "opredelenie" in kart:
                v = dataclasses.replace(v, dividendy=True)
            assert zapisano[i] == {variant.hesh(v)[:16]}, (n, i)
            vsego += 1
    assert vsego >= 490


def test_null_po_sile_ne_vhodit_v_hesh_i_ves_bez_polya_prezhnij():
    d = karta()
    assert d["S1"]["ves"] == {"mnozhitel": 2.0}
    a = h(d)
    b = h(izm(d, ves={"mnozhitel": 2.0, "po_sile": None}))
    c = h(izm(d, "S2", ves={"mnozhitel": 1.6, "po_sile": None}))
    assert a == b == c
    assert "po_sile" not in json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, ves={"mnozhitel": 2.0, "po_sile": None}))))


@pytest.mark.parametrize("pole", ["uderzhanie_dnej", "vtoroj_den"])
def test_null_polya_bloka_ne_vhodit_v_hesh(pole):
    d = karta()
    assert h(d) == h(izm(d, blok={pole: None})) == h(izm(d, "S2", blok={pole: None}))
    assert pole not in json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={pole: None}))))


def test_znacheniya_vhodyat_v_hesh_i_razlichayutsya():
    d = karta()
    hs = {h(d)}
    ves = lambda **kw: dict(kw)
    for sid, m in (("S1", 2.0), ("S2", 1.6)):
        for v in (ves(po_sile={"maks": 1.5}), ves(po_sile={"maks": 2.0}), ves(po_sile={"stupen": {"ot": 3.0, "mnozhitel": 2.0}}), ves(po_sile={"stupen": {"ot": 3.5, "mnozhitel": 2.0}}),
                  ves(po_sile={"stupen": {"ot": 3.0, "mnozhitel": 3.0}}), ves(mnozhitel=1.6 if sid == "S1" else 2.0)):
            hs.add(h(izm(d, sid, ves={"mnozhitel": 1.0, **v})))
    assert len(hs) == 1 + 12                                             # 6 значений × 2 стратегии (последнее — обычный mnozhitel, не равный базовому), все различны и не равны базе
    for blok in ({"uderzhanie_dnej": 1}, {"uderzhanie_dnej": 2}, {"vtoroj_den": "dobavit"}, {"vtoroj_den": "tolko"}):
        for sid in ("S1", "S2"):
            hs.add(h(izm(d, sid, blok=blok)))
    assert len(hs) == 1 + 12 + 8


def test_ves_bez_mnozhitelya_ravno_mnozhitel_1():
    d = karta()
    a = h(izm(d, ves={"po_sile": {"maks": 1.5}}))
    b = h(izm(d, ves={"mnozhitel": 1.0, "po_sile": {"maks": 1.5}}))
    c = h(izm(d, ves={"mnozhitel": 2.0, "po_sile": {"maks": 1.5}}))
    assert a == b != c


def test_po_sile_vhodit_v_opisanie_bez_nulej_vnutri_lishnih_klyuchej_prezhnih_poley():
    d = karta()
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, ves=MAKS))), sort_keys=True)
    assert '"po_sile": {"maks": 1.5, "stupen": null}' in s
    assert "uderzhanie_dnej" not in s and "vtoroj_den" not in s
