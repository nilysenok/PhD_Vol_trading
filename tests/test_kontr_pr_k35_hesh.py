"""K35: хэши прежних вариантов не меняются (регресс до начала круга 22): хэш каждого варианта кругов 1–21 равен записанному в таблице круга (`KRUG_<N>.csv`, первые 16 знаков, посчитан до K35);
новые поля в хэш входят, `null` / отсутствие ключа — нет."""
import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest

import kontr_pr_k35 as K
from moex_volatility.kontr.pravila import krug, variant

DOC = Path(krug.VARIANTY).parent
NET = {"srednyaya": {"tip": "net"}}


def test_hesh_variantov_kartochek_1_21_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 22):
        kart = json.loads((Path(krug.VARIANTY) / f"KARTOCHKA_{n}.json").read_text(encoding="utf-8"))
        zapisano = pd.read_csv(DOC / f"KRUG_{n}.csv").groupby("variant")["hesh_varianta"].agg(lambda s: set(s))
        for i in kart["varianty"]:
            if "sborka" in json.loads((Path(krug.VARIANTY) / f"{i}.json").read_text(encoding="utf-8")):         # сборка (K29): не вариант — хэш по составу, сверяет регресс `krug --karta 19`
                continue
            v = variant.zagruzit(Path(krug.VARIANTY) / f"{i}.json")
            if "opredelenie" in kart:
                v = dataclasses.replace(v, dividendy=True)
            assert zapisano[i] == {variant.hesh(v)[:16]}, (n, i)
            vsego += 1
    assert vsego >= 380


def dnevnoj(**dop):
    return {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": {**NET, "max_bar": 5}, **({"dop": dop} if dop else {})}


def hesh(s):
    return variant.hesh(variant.iz_slovarya({"id": "t", "S1": s, "S2": s}))


def test_obem_z_null_i_otsutstvie_klyucha_ne_menyayut_hesh_znachenie_menyaet():
    bez = hesh(dnevnoj())
    assert hesh(dnevnoj(obem_z=None)) == bez
    a, b, c = hesh(dnevnoj(obem_z={"okno": 60, "porog": 2.0})), hesh(dnevnoj(obem_z={"okno": 20, "porog": 2.0})), hesh(dnevnoj(obem_z={"okno": 60, "porog": 1.0}))
    assert len({bez, a, b, c}) == 4
    assert hesh(dnevnoj(cena_z={"okno": 20, "porog": 1.0})) != bez and hesh(dnevnoj(rezhim_vol_max=1.5)) != bez              # прежние поля dop не пострадали
    assert "obem_z" not in json.dumps(variant._bez_novyh_umolchanij(variant.v_slovar(variant.iz_slovarya({"id": "t", "S1": dnevnoj(), "S2": dnevnoj()}))))


@pytest.mark.parametrize("imya,blok,drugoe", [
    ("impuls", K.ip_(), [("vremya", "10:20"), ("okno", 20), ("porog", 3.0), ("cel", 0.5), ("vyhod_vremya", "11:20")]),
    ("lozhnyj_proboj", K.lp_(), [("okno", 5), ("do_vremeni", "14:50"), ("cel", 1.0), ("vyhod_vremya", "11:20")]),
])
def test_blok_vhodit_v_hesh_null_net(imya, blok, drugoe):
    def kart(b):
        return variant.iz_slovarya({"id": "t", "S1": K.pravila_d(imya, b), "S2": K.pravila_d(imya, K.ip_("polosa") if imya == "impuls" else K.lp_("polosa", 5, 1.0)), "den": "osnovnaya"})
    osnova = variant.hesh(kart(blok))
    for pole, znach in drugoe:
        assert variant.hesh(kart({**blok, pole: znach})) != osnova, pole
    d = K.pravila_d(imya, None)
    d["vyhod"] = {"srednyaya": {"tip": "z", "z": 0.5}}
    bez = {k: v for k, v in d.items() if k != imya}
    assert variant.hesh(variant.iz_slovarya({"id": "t", "S1": d, "S2": d})) == variant.hesh(variant.iz_slovarya({"id": "t", "S1": bez, "S2": bez}))
    assert imya not in json.dumps(variant._bez_novyh_umolchanij(variant.v_slovar(variant.iz_slovarya({"id": "t", "S1": d, "S2": d}))))
