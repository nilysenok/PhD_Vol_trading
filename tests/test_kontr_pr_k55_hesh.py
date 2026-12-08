"""K55: хэши вариантов кругов 1–37 равны записанным в таблицах; новые поля `razryv_otkr.rynok_bar1`, `pered`, `zapas_do_celi` входят в хэш при значении и не входят при `null`."""
import json

import pandas as pd
import pytest

import test_kontr_pr_k53_hesh as H53
from moex_volatility.kontr.pravila import variant

VAR, DOC = H53.VAR, H53.DOC
h, izm, karta = H53.h, H53.izm, H53.karta
POLYA = {"rynok_bar1": "protiv", "pered": {"vid": "dvizhenie", "dnej": 5, "znak": "po", "porog": 0.5}, "zapas_do_celi": 0.5}


def test_hesh_variantov_kartochek_1_37_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 38):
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


@pytest.mark.parametrize("pole", sorted(POLYA))
def test_null_polya_ne_vhodit_v_hesh(pole):
    d = karta()
    assert h(d) == h(izm(d, blok={pole: None})) == h(izm(d, "S2", blok={pole: None}))
    assert pole not in json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={pole: None}))))


def test_vse_novye_null_odnovremenno_ne_menyayut_hesh():
    d = karta()
    assert h(d) == h(izm(d, blok={k: None for k in POLYA}))


def test_znacheniya_vhodyat_v_hesh_i_razlichayutsya():
    d = karta()
    hs = {h(d)}
    znach = [{"rynok_bar1": v} for v in ("protiv", "po", "otn_protiv")] + [{"pered": x} for x in (
        POLYA["pered"], {**POLYA["pered"], "znak": "protiv"}, {**POLYA["pered"], "porog": 1.0}, {**POLYA["pered"], "dnej": 10}, {"vid": "seriya", "dnej": 2}, {"vid": "seriya", "dnej": 3})] + [{"zapas_do_celi": x} for x in (0.3, 0.5, 0.75)]
    for blok in znach:
        for sid in ("S1", "S2"):
            hs.add(h(izm(d, sid, blok=blok)))
    assert len(hs) == 1 + 2 * len(znach)


def test_znachenie_vhodit_v_opisanie_bez_nulej_drugih_poley():
    d = karta()
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={"rynok_bar1": "po"}))), sort_keys=True)
    assert '"rynok_bar1": "po"' in s and "zapas_do_celi" not in s and "pered" not in s
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={"zapas_do_celi": 0.5}))), sort_keys=True)
    assert '"zapas_do_celi": 0.5' in s and "rynok_bar1" not in s


def test_opisanie_polej_polnoe_i_v_dokumente_k55():
    tekst = (DOC / "DVIZHOK.md").read_text(encoding="utf-8")
    puti = [p for p, _ in variant.opisanie_poley() if p.startswith(("razryv_otkr.rynok_bar1", "razryv_otkr.pered", "razryv_otkr.zapas_do_celi"))]
    assert len(puti) == 6 and all(p in tekst for p in puti) and "Дополнение K55" in tekst
