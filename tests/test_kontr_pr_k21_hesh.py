"""K21: значения по умолчанию новых полей (`vhod.beta_okno` 250, `vhod.gruppy` "", `dop.cena_z` null) в хэш варианта не входят — хэши всех прежних карточек
(`varianty/*.json`) равны хэшу по правилу ДО K21 (копия правила в тесте, без новых ключей); не по умолчанию — входят. Файлы группировок входят в `sha_koda`."""
import hashlib
import json
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import dannye_tf, krug, variant
from test_kontr_pr_k21_baza import VYH


def hesh_do_k21(v):
    """Правило хэша до K21 (K16–K18), переписано здесь: из описания убраны ключи K21, остальное — как `variant._bez_novyh_umolchanij`."""
    d = json.loads(json.dumps(variant.v_slovar(v)))
    for sid in ("S1", "S2"):
        d[sid]["vhod"].pop("beta_okno")
        d[sid]["vhod"].pop("gruppy")
        d[sid]["dop"].pop("cena_z")
        if d[sid]["vhod"].get("baza") == "cena":
            del d[sid]["vhod"]["baza"]
        if d[sid]["dop"].get("rezhim_vol_min") is None:
            d[sid]["dop"].pop("rezhim_vol_min", None)
        if d[sid].get("ansambl") is None:
            d[sid].pop("ansambl", None)
    if d.get("dividendy") is False:
        del d["dividendy"]
    if d.get("den") == "fajl":
        del d["den"]
    return hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def varianty_kartochek(nomera):
    """Идентификаторы вариантов из `varianty/KARTOCHKA_<n>.json` (без повторов, порядок сохранён)."""
    ids = []
    for n in nomera:
        ids += json.loads((Path(krug.VARIANTY) / f"KARTOCHKA_{n}.json").read_text(encoding="utf-8"))["varianty"]
    return list(dict.fromkeys(ids))


def novye_polya_zadany(v):
    """Хоть один из новых полей K21 не по умолчанию (`beta_okno` ≠ 250, `gruppy` непусто, `cena_z` задан) — хотя бы в одном сигнале."""
    return any(h.vhod.beta_okno != 250 or h.vhod.gruppy or h.dop.cena_z is not None for h in (v.S1, v.S2))


def test_hesh_vseh_prezhnih_kartochek_ne_izmenilsya():
    ids = varianty_kartochek(range(1, 8))                                          # карточки кругов 1–7: A–G (172 записи в списках, 168 разных)
    assert len(ids) == 168 and {i[0] for i in ids} == set("ABCDEFG")
    for i in ids:
        v = variant.zagruzit(Path(krug.VARIANTY) / f"{i}.json")
        assert variant.hesh(v) == hesh_do_k21(v), i


def test_kartochki_kruga_8_novye_polya_vhodyat_v_hesh():
    ids = varianty_kartochek([8])
    assert len(ids) == 28
    zadany = []
    for i in ids:
        v = variant.zagruzit(Path(krug.VARIANTY) / f"{i}.json")
        if novye_polya_zadany(v):
            zadany.append(i)
            assert variant.hesh(v) != hesh_do_k21(v), i                            # новое поле не по умолчанию обязано менять хэш
        else:
            assert variant.hesh(v) == hesh_do_k21(v), i                            # только умолчания — хэш как до K21
    assert len(zadany) >= 14                                                       # H07–H16 (gruppy) и H17–H20 (cena_z)


def slovar(**vhod):
    s = {"vhod": vhod, "vyhod": VYH}
    return {"id": "t", "S1": s, "S2": s}


def test_umolchaniya_ne_vhodyat_v_hesh_a_znacheniya_vhodyat():
    bazovyj = variant.hesh(variant.iz_slovarya(slovar(baza="ostatok_beta")))
    yavno = variant.iz_slovarya({**slovar(baza="ostatok_beta", beta_okno=250, gruppy=""), "S1": {"vhod": {"baza": "ostatok_beta", "beta_okno": 250, "gruppy": ""},
                                                                                              "dop": {"cena_z": None}, "vyhod": VYH}})
    assert variant.hesh(yavno) == bazovyj
    assert variant.hesh(variant.iz_slovarya(slovar(baza="ostatok_beta", beta_okno=120))) != bazovyj
    assert variant.hesh(variant.iz_slovarya(slovar(baza="otnositelno_indeksa"))) != bazovyj
    gr = lambda n: variant.hesh(variant.iz_slovarya(slovar(baza="otnositelno_gruppy", gruppy=n)))
    assert gr("otrasli") != gr("pary")
    s = {"vhod": {}, "dop": {"cena_z": {"okno": 20, "porog": 1.0}}, "vyhod": VYH}
    s0 = {"vhod": {}, "vyhod": VYH}
    h = lambda x: variant.hesh(variant.iz_slovarya({"id": "t", "S1": x, "S2": x}))
    assert h(s) != h(s0)
    s2 = {"vhod": {}, "dop": {"cena_z": {"okno": 20, "porog": 1.5}}, "vyhod": VYH}
    assert h(s2) != h(s)


def test_sha_koda_zavisit_ot_fajlov_gruppirovok(tmp_path):
    (tmp_path / "gruppy").mkdir()
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    h0 = dannye_tf.sha_koda(tmp_path)
    (tmp_path / "gruppy" / "g.csv").write_text("ticker,gruppa\nA,1\nB,1\n", encoding="utf-8")
    h1 = dannye_tf.sha_koda(tmp_path)
    (tmp_path / "gruppy" / "g.csv").write_text("ticker,gruppa\nA,1\nB,2\n", encoding="utf-8")
    assert len({h0, h1, dannye_tf.sha_koda(tmp_path)}) == 3
