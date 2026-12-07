"""K36: хэши прежних вариантов не меняются: хэш каждого варианта кругов 1–22 равен записанному в таблице круга (`KRUG_<N>.csv`, посчитан до K36); новые поля `razryv_otkr.maks`, `razryv_otkr.stop`,
`dop.ibs`, `dop.shirota` в хэш входят при значении и не входят при `null` / отсутствии ключа."""
import dataclasses
import json
from pathlib import Path

import pandas as pd

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import krug, variant

DOC = Path(krug.VARIANTY).parent
NET = {"srednyaya": {"tip": "net"}}


def test_hesh_variantov_kartochek_1_22_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 23):
        kart = json.loads((Path(krug.VARIANTY) / f"KARTOCHKA_{n}.json").read_text(encoding="utf-8"))
        zapisano = pd.read_csv(DOC / f"KRUG_{n}.csv").groupby("variant")["hesh_varianta"].agg(lambda s: set(s))
        for i in kart["varianty"]:
            if "sborka" in json.loads((Path(krug.VARIANTY) / f"{i}.json").read_text(encoding="utf-8")):
                continue
            v = variant.zagruzit(Path(krug.VARIANTY) / f"{i}.json")
            if "opredelenie" in kart:
                v = dataclasses.replace(v, dividendy=True)
            assert zapisano[i] == {variant.hesh(v)[:16]}, (n, i)
            vsego += 1
    assert vsego >= 390


def dnevnoj(**dop):
    return {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": {**NET, "max_bar": 5}, **({"dop": dop} if dop else {})}


def hesh(s, s2=None):
    return variant.hesh(variant.iz_slovarya({"id": "t", "S1": s, "S2": s2 or s}))


def test_dop_ibs_i_shirota_null_ne_menyayut_hesh_znachenie_menyaet():
    bez = hesh(dnevnoj())
    assert hesh(dnevnoj(ibs=None)) == bez and hesh(dnevnoj(shirota=None)) == bez and hesh(dnevnoj(ibs=None, shirota=None, obem_z=None)) == bez
    znach = [hesh(dnevnoj(ibs={"porog": 0.1})), hesh(dnevnoj(ibs={"porog": 0.2})),
             hesh(dnevnoj(shirota={"okno": 20, "porog": 2.0, "dolya_max": 0.12})), hesh(dnevnoj(shirota={"okno": 20, "porog": 2.0, "dolya_max": 0.24})),
             hesh(dnevnoj(shirota={"okno": 20, "porog": 2.0, "dolya_min": 0.5})), hesh(dnevnoj(shirota={"okno": 10, "porog": 2.0, "dolya_min": 0.5})),
             hesh(dnevnoj(shirota={"okno": 20, "porog": 1.0, "dolya_min": 0.5}))]
    assert len({bez, *znach}) == 8
    d = variant.v_slovar(variant.iz_slovarya({"id": "t", "S1": dnevnoj(), "S2": dnevnoj()}))
    s = json.dumps(variant._bez_novyh_umolchanij(d))
    assert "ibs" not in s and "shirota" not in s


def test_maks_i_stop_null_ne_menyayut_hesh_znachenie_menyaet():
    def kart(**kw):
        a = K.pravila_d("razryv_otkr", {**K.ro("z", 20, 1.5, 0.5), **kw})
        b = K.pravila_d("razryv_otkr", {**K.ro("polosa_razryva", 60, 4.0, 0.5), **kw})
        return variant.hesh(variant.iz_slovarya({"id": "t", "S1": a, "S2": b, "den": "osnovnaya"}))
    bez = kart()
    assert kart(maks=None) == bez and kart(stop=None) == bez and kart(maks=None, stop=None) == bez
    znach = [kart(maks=6.0), kart(maks=7.0), kart(stop=1.0), kart(stop=0.5), kart(maks=6.0, stop=1.0)]
    assert len({bez, *znach}) == 6
    d = K.pravila_d("razryv_otkr", K.ro("z", 20, 1.5, 0.5))
    s = json.dumps(variant._bez_novyh_umolchanij(variant.v_slovar(variant.iz_slovarya({"id": "t", "S1": d, "S2": K.pravila_d("razryv_otkr", K.ro("polosa", 20, 1.5, 0.5)), "den": "osnovnaya"}))))
    assert "maks" not in s and "stop" not in s.replace("stop_atr", "")
