"""K56: хэши вариантов кругов 1–38 равны записанным в таблицах; новые поля `razryv_otkr.cel2`, `ves.na_den`, `ves.posle` входят в хэш при значении и не входят при `null`; описание полей полно и есть в `DVIZHOK.md`."""
import copy
import json

import pandas as pd
import pytest

import test_kontr_pr_k53_hesh as H53
from moex_volatility.kontr.pravila import variant

VAR, DOC = H53.VAR, H53.DOC
h, karta = H53.h, H53.karta
CEL2 = {"dolya": 0.5, "cel": 1.0}
NA = {"byudzhet": 5.0, "predel": 3.0}
POSLE = {"ishod": "ubytok", "dnej": 1, "koef": 0.5}


def izm(d, sid="S1", blok=None, ves=None):
    """Копия карточки: blok — замены полей `razryv_otkr`, ves — замена словаря `ves` целиком."""
    d = copy.deepcopy(d)
    d[sid]["razryv_otkr"].update(blok or {})
    if ves is not None:
        d[sid]["ves"] = ves
    return d


def test_hesh_variantov_kartochek_1_38_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 39):
        kart = json.loads((VAR / f"KARTOCHKA_{n}.json").read_text(encoding="utf-8"))
        zapisano = pd.read_csv(DOC / f"KRUG_{n}.csv").groupby("variant")["hesh_varianta"].agg(lambda s: set(s))
        for i in kart["varianty"]:
            if "sborka" in json.loads((VAR / f"{i}.json").read_text(encoding="utf-8")):
                continue
            v = variant.zagruzit(VAR / f"{i}.json")
            if "opredelenie" in kart:
                v = H53.dataclasses.replace(v, dividendy=True)
            assert zapisano[i] == {variant.hesh(v)[:16]}, (n, i)
            vsego += 1
    assert vsego >= 500


def test_null_cel2_ne_vhodit_v_hesh():
    d = karta()
    assert h(d) == h(izm(d, blok={"cel2": None})) == h(izm(d, "S2", blok={"cel2": None}))
    assert "cel2" not in json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={"cel2": None}))))


@pytest.mark.parametrize("pole", ["na_den", "posle"])
def test_null_polya_ves_ne_vhodit_v_hesh(pole):
    d = karta()
    assert d["S1"]["ves"] == {"mnozhitel": 2.5}
    assert h(d) == h(izm(d, ves={"mnozhitel": 2.5, pole: None})) == h(izm(d, "S2", ves={"mnozhitel": 2.1, pole: None}))
    assert pole not in json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, ves={"mnozhitel": 2.5, pole: None}))))


def test_vse_novye_null_odnovremenno_ne_menyayut_hesh():
    d = karta()
    assert h(d) == h(izm(d, blok={"cel2": None}, ves={"mnozhitel": 2.5, "na_den": None, "posle": None}))


def test_znacheniya_vhodyat_v_hesh_i_razlichayutsya():
    d = karta()
    hs = {h(d)}
    bloki = [{"dolya": 0.5, "cel": 1.0}, {"dolya": 0.5, "cel": 0.75}, {"dolya": 0.33, "cel": 1.0}, {"dolya": 0.5, "cel": 1.25}]
    ves = [{"na_den": NA}, {"na_den": {"byudzhet": 5.0, "predel": 5.0}}, {"na_den": {"byudzhet": 7.5, "predel": 3.0}}] + [
        {"mnozhitel": 2.5, "posle": p} for p in (POSLE, {**POSLE, "ishod": "pribyl"}, {**POSLE, "dnej": 2}, {**POSLE, "koef": 0.25})]
    for sid in ("S1", "S2"):
        for b in bloki:
            hs.add(h(izm(d, sid, blok={"cel2": b})))
        for v in ves:
            hs.add(h(izm(d, sid, ves=v)))
    assert len(hs) == 1 + 2 * (len(bloki) + len(ves))


def test_znachenie_vhodit_v_opisanie_bez_nulej_drugih_poley():
    d = karta()
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={"cel2": CEL2}))), sort_keys=True)
    assert '"cel2": {"cel": 1.0, "dolya": 0.5}' in s and "na_den" not in s and "posle" not in s
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, ves={"na_den": NA}))), sort_keys=True)
    assert '"na_den": {"byudzhet": 5.0, "predel": 3.0}' in s and "cel2" not in s and "posle" not in s and '"mnozhitel": 1.0' in s
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, ves={"mnozhitel": 2.5, "posle": POSLE}))), sort_keys=True)
    assert '"posle": {"dnej": 1, "ishod": "ubytok", "koef": 0.5}' in s and "na_den" not in s


def test_opisanie_polej_polnoe_i_v_dokumente_k56():
    tekst = (DOC / "DVIZHOK.md").read_text(encoding="utf-8")
    puti = [p for p, _ in variant.opisanie_poley() if p.startswith(("razryv_otkr.cel2", "ves.na_den", "ves.posle"))]
    assert len(puti) == 7 and all(p in tekst for p in puti) and "Дополнение K56" in tekst
