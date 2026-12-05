"""G1 (описание варианта) и G11: поля варианта, допустимые значения, чтение карточки, полнота описания в DVIZHOK.md."""
import json
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

KOREN = Path(__file__).resolve().parents[1]
DVIZHOK = KOREN / "docs" / "plany" / "kontr" / "pravila" / "DVIZHOK.md"


def karta(**izm):
    d = {"id": "t1", "opisanie": "проба", "S1": {}, "S2": {}}
    d.update(izm)
    return d


def test_umolchaniya_i_krug_json():
    v = variant.iz_slovarya(karta())
    assert v.S1.tf_signala == v.S1.tf_vhoda == "1d" and v.S1.vhod.okno == 20 and v.S1.parametry.rezhim == "postoyannye"
    v2 = variant.iz_slovarya(json.loads(json.dumps(variant.v_slovar(v))))      # asdict → JSON → вариант
    assert v2 == v and variant.hesh(v2) == variant.hesh(v)


def test_polnyj_primer_vseh_poley():
    p = {"tf_signala": "4h", "tf_vhoda": "1h", "sessii": "vse", "napravleniya": "dlinnye",
         "vhod": {"okno": 30, "porog": 2.5, "razvorot": True},
         "trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 100, "naklon": True, "adx_okno": 14, "adx_porog": 25.0},
         "obem": {"min_obem": {"okno": 20, "doli": 0.5}, "max_obem": {"okno": 5, "doli": 1.0}, "oborot": {"okno": 20, "min_rub": 1.0e6}},
         "rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 50},
         "dop": {"rezhim_vol_max": 1.2, "serija": {"n": 5, "k": 3}},
         "vyhod": {"srednyaya": {"tip": "doliya", "doliya": 0.5}, "max_bar": 12, "stop_atr": 1.5, "cel_atr": 3.0, "atr_okno": 14, "pauza": 2,
                   "chastichnyj": {"doliya": 0.5, "uroven_atr": 1.0}},
         "otbor": {"n_sil": 3, "sila": "vyhod", "pribylnost": {"okno_let": 2, "min_summa": 0.0}},
         "parametry": {"rezhim": "odni_na_vse", "setka": {"vhod.okno": [15, 20], "vyhod.stop_atr": [1.0, 1.5]}, "kriterij": "summa", "okno_let": 2}}
    v = variant.iz_slovarya(karta(S1=p, S2=p))
    assert v.S1.vyhod.chastichnyj.uroven_atr == 1.0 and v.S1.obem.oborot.min_rub == 1.0e6 and v.S1.dop.serija.k == 3
    kombo = variant.komplekty(v.S1.parametry)
    assert len(kombo) == 4 and kombo[0] == {"vhod.okno": 15, "vyhod.stop_atr": 1.0}      # ключи по алфавиту, значения как в карточке
    q = variant.primenit(v.S1, kombo[3])
    assert q.vhod.okno == 20 and q.vyhod.stop_atr == 1.5 and q.vhod.porog == 2.5


@pytest.mark.parametrize("izm,tekst", [
    ({"S1": {"tf_signala": "5m"}}, "tf_signala"),
    ({"S1": {"tf_signala": "1h", "tf_vhoda": "1d"}}, "старше"),
    ({"S1": {"sessii": "noch"}}, "sessii"),
    ({"S1": {"napravleniya": "korotkie"}}, "napravleniya"),
    ({"S1": {"vhod": {"okno": 1}}}, "vhod.okno"),
    ({"S1": {"vhod": {"porog": 0}}}, "vhod.porog"),
    ({"S1": {"vhod": {"okno": "20"}}}, "целое"),
    ({"S1": {"vhod": {"nepravda": 1}}}, "неизвестные ключи"),
    ({"S1": {"trend": {"rezhim": "vsegda"}}}, "trend.rezhim"),
    ({"S1": {"tf_vhoda": "1h", "tf_signala": "1h", "trend": {"rezhim": "po_trendu", "tf": "10m"}}}, "младше"),
    ({"S1": {"vyhod": {"srednyaya": {"tip": "net"}}}}, "нет ни одного выхода"),
    ({"S1": {"vyhod": {"cel_atr": 1.0, "chastichnyj": {"doliya": 0.5, "uroven_atr": 2.0}}}}, "не ниже цели"),
    ({"S1": {"vyhod": {"chastichnyj": {"doliya": 1.0, "uroven_atr": 1.0}}}}, "chastichnyj.doliya"),
    ({"S1": {"otbor": {"n_sil": 0}}}, "n_sil"),
    ({"S1": {"parametry": {"rezhim": "svoi"}}}, "setka пуста"),
    ({"S1": {"parametry": {"rezhim": "postoyannye", "setka": {"vhod.okno": [10]}}}}, "пуста при postoyannye"),
    ({"S1": {"parametry": {"rezhim": "svoi", "setka": {"vhod.razvorot": [1]}}}}, "не числовое"),
    ({"S1": {"parametry": {"rezhim": "svoi", "setka": {"vhod.nema": [1]}}}}, "нет поля"),
    ({"S1": {"parametry": {"rezhim": "svoi", "setka": {"vhod.okno": [15.5]}}}}, "целое"),
    ({"S3": {}}, "неизвестные ключи"),
])
def test_oshibki(izm, tekst):
    with pytest.raises(variant.VariantOshibka, match=tekst):
        variant.iz_slovarya(karta(**izm))


def test_setka_proverjaetsya_po_kazhdoj_kombinacii():
    with pytest.raises(variant.VariantOshibka):
        variant.iz_slovarya(karta(S1={"parametry": {"rezhim": "svoi", "setka": {"vhod.okno": [20, 1]}}}))      # окно 1 вне допуска
    big = {"vhod.okno": list(range(5, 25)), "vhod.porog": [1.5, 2.0, 2.5], "vyhod.max_bar": list(range(5, 15))}
    with pytest.raises(variant.VariantOshibka, match="комбинаций"):
        variant.iz_slovarya(karta(S1={"parametry": {"rezhim": "svoi", "setka": big}}))


def test_opisanie_polej_polnoe_i_v_dokumente():
    """G11: у каждого поля набора правил есть допустимые значения и абзац в DVIZHOK.md."""
    polya = variant.opisanie_poley()
    assert len(polya) >= 40 and all(dop for _, dop in polya)
    tekst = DVIZHOK.read_text(encoding="utf-8")
    net = [p for p, _ in polya if f"`{p}`" not in tekst]
    assert net == [], f"в DVIZHOK.md нет полей: {net}"


def test_primer_json_iz_dokumenta_chitaetsya():
    """Первый блок ```json в DVIZHOK.md — рабочая карточка (дирижёр пишет карточки по нему)."""
    tekst = DVIZHOK.read_text(encoding="utf-8")
    blok = tekst.split("```json", 1)[1].split("```", 1)[0]
    v = variant.iz_slovarya(json.loads(blok))
    assert v.id == "primer_01" and v.S1.tf_signala == "4h" and v.S1.tf_vhoda == "10m" and v.S1.parametry.rezhim == "svoi"
    assert v.S2.vyhod.srednyaya.tip == "peresechenie" and len(variant.komplekty(v.S1.parametry)) == 9


def test_primenit_ne_menyaet_ishodnyj_nabor():
    v = variant.iz_slovarya(karta())
    q = variant.primenit(v.S1, {"vhod.okno": 25})
    assert v.S1.vhod.okno == 20 and q.vhod.okno == 25
    with pytest.raises(Exception):
        v.S1.vhod.okno = 3          # неизменяемость
