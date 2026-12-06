"""K24, G6: допуски `tf_signala = 1w` — ошибка загрузки вне контракта карточки круга 13; допустимое грузится и хэшируется (хэш зависит от `tf_signala`)."""
import pytest

from moex_volatility.kontr.pravila import variant

VYH = {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 10}


def karta(**kw):
    s = {"tf_signala": "1w", "tf_vhoda": "1d", "vhod": {"okno": 20, "porog": 2.0}, "vyhod": VYH}
    s.update(kw)
    return variant.iz_slovarya({"id": "n", "S1": s, "S2": s, "den": "osnovnaya", "dividendy": True})


def test_dopustimoe_gruzitsya():
    for kw in ({}, {"napravleniya": "dlinnye"}, {"rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 200}},
               {"trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 200}}, {"vyhod": {"srednyaya": {"tip": "net"}, "max_bar": 10}},
               {"otbor": {"n_sil": 3}}, {"dop": {"rezhim_vol_max": 1.5}, "obem": {"min_obem": {"okno": 4, "doli": 0.5}}},
               {"vyhod": {"srednyaya": {"tip": "peresechenie"}, "max_bar": 5, "stop_atr": 2.0, "cel_atr": 3.0}}):
        assert karta(**kw).S1.tf_signala == "1w"
    assert karta().S1.vhod.okno == 20


@pytest.mark.parametrize("kw", [
    {"tf_vhoda": "1h"}, {"tf_vhoda": "4h"}, {"tf_vhoda": "10m"},                              # 1w только при входе 1d
    {"trend": {"rezhim": "po_trendu", "tf": "1w", "okno": 20}},                               # trend.tf = 1w
    {"rynok": {"rezhim": "vyshe", "tf": "1w", "okno": 20}},                                   # rynok.tf = 1w
    {"vhod": {"okno": 20, "porog": 2.0, "baza": "otnositelno_indeksa"}},                      # относительные базы — вне контракта (выбор K24: ошибка)
    {"vhod": {"okno": 20, "porog": 2.0, "baza": "dohodnost"}, "vyhod": {"srednyaya": {"tip": "net"}, "max_bar": 5}},
    {"vhod": {"okno": 20, "porog": 2.0, "razvorot": True}},
    {"ansambl": {"vhod.okno": [10, 20]}},
    {"parametry": {"rezhim": "svoi", "setka": {"vhod.okno": [10, 20]}}},
    {"otbor": {"pribylnost": {"okno_let": 2, "min_summa": 0.0}}},
])
def test_vne_kontrakta_oshibka_zagruzki(kw):
    with pytest.raises(variant.VariantOshibka):
        karta(**kw)


def test_tf_vhoda_ne_mozhet_byt_nedelej_i_neizvestnyj_tf_signala():
    for kw in ({"tf_vhoda": "1w", "tf_signala": "1w"}, {"tf_signala": "2w"}, {"tf_signala": "1m"}):
        with pytest.raises(variant.VariantOshibka):
            karta(**kw)
    with pytest.raises(variant.VariantOshibka):
        variant.iz_slovarya({"id": "n", "S1": {"tf_signala": "1d", "trend": {"rezhim": "po_trendu", "tf": "1w"}, "vyhod": VYH}, "S2": {"vyhod": VYH}})


def test_hesh_zavisit_ot_tf_signala_i_ne_menyaet_prezhnie():
    a, b = karta(), karta(tf_signala="1d")
    assert variant.hesh(a) != variant.hesh(b)
    assert "1w" in str(variant.v_slovar(a)) and variant.hesh(a) == variant.hesh(karta())
    assert variant.opisanie_poley()                              # описание полей полно (`DOPUSTIMO["tf_signala"]` упоминает 1w)
    assert "1w" in dict(variant.opisanie_poley())["tf_signala"]
