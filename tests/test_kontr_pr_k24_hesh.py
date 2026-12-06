"""K24, G7 (часть): хэши всех вариантов кругов 1–12 равны записанным в `KRUG_<N>.csv` (столбец `hesh_varianta` посчитан кодом до K24): правка `tf_signala` не
меняет ни одного прежнего хэша. Побайтное сравнение самих `KRUG_<N>*.csv` — командой `krug --karta N` и `cmp` (GATES_K24.md, G7)."""
import dataclasses
import json
from pathlib import Path

import pandas as pd

from moex_volatility.kontr.pravila import krug, variant

DOC = Path(krug.VARIANTY).parent


def test_hesh_variantov_kartochek_1_12_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 13):
        kart = json.loads((Path(krug.VARIANTY) / f"KARTOCHKA_{n}.json").read_text(encoding="utf-8"))
        zapisano = pd.read_csv(DOC / f"KRUG_{n}.csv").groupby("variant")["hesh_varianta"].agg(lambda s: set(s))
        for i in kart["varianty"]:
            v = variant.zagruzit(Path(krug.VARIANTY) / f"{i}.json")
            if "opredelenie" in kart:
                v = dataclasses.replace(v, dividendy=True)
            assert zapisano[i] == {variant.hesh(v)[:16]}, (n, i)          # в таблицах — первые 16 знаков
            vsego += 1
    assert vsego >= 280
