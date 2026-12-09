"""Круг 20, часть А (Z45, К23): правило принятия (`krug20_a_tabl.prinyatie`, У-15) на синтетической таблице REZ: известный ответ и «попробуй сломать» — перепутанный знак, пустой горизонт, контроль с выигрышем, допуск 1e-12 на т2019."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.gibrid import krug20_a_tabl as T

HS = (1, 5, 22)


def rez(sloj_full=-1e-3, sloj_t19=-1e-3, kontrol_full=1e-3) -> pd.DataFrame:
    """М17: Г19д = 1 на всех срезах; слой — Г19д + приращение; контроль — Г19д + приращение (full)."""
    rows = []
    for h in HS:
        for per in ("full", "T2019"):
            rows += [dict(pravilo="G19d", h=h, period=per, m17=1.0), dict(pravilo="G20a_sg", h=h, period=per, m17=1.0 + (sloj_full if per == "full" else sloj_t19)),
                     dict(pravilo="G20a_sg_k", h=h, period=per, m17=1.0 + kontrol_full)]
    return pd.DataFrame(rows)


IZM = {h: True for h in HS}


def test_prinyat_kogda_full_nizhe_t2019_ne_vyshe_kontrol_bez_vyigrysha():
    assert T.prinyatie(rez(), IZM)["prinyat"] is True


def test_ne_prinyat_esli_slovo_perepuntano_full_vyshe():
    r = T.prinyatie(rez(sloj_full=+1e-3), IZM)
    assert r["prinyat"] is False and "на full не ниже Г19д: h1, h5, h22" in r["prichina"]


def test_ne_prinyat_esli_t2019_vyshe_osnovy_bolshe_dopuska_i_prinyat_v_dopuske():
    assert T.prinyatie(rez(sloj_t19=+1e-9), IZM)["prinyat"] is False
    assert T.prinyatie(rez(sloj_t19=+1e-13), IZM)["prinyat"] is True


def test_ne_prinyat_esli_kontrol_dal_vyigrysh_i_prinyat_esli_kontrol_ravnyj_osnove():
    r = T.prinyatie(rez(kontrol_full=-1e-6), IZM)
    assert r["prinyat"] is False and "контроль дал выигрыш" in r["prichina"]
    assert T.prinyatie(rez(kontrol_full=0.0), IZM)["prinyat"] is True


def test_pustoj_sloj_ne_prinyat_i_pustoj_gorizont_ne_uchityvaetsya():
    assert T.prinyatie(rez(), {h: False for h in HS})["prinyat"] is False
    r = rez()
    r.loc[(r["pravilo"] == "G20a_sg") & (r["h"] == 22), "m17"] = 1.0 + 5e-3  # на h22 слой выше основы, но пуст там — не считается
    assert T.prinyatie(r, {1: True, 5: True, 22: False})["prinyat"] is True
    assert T.prinyatie(r, IZM)["prinyat"] is False
