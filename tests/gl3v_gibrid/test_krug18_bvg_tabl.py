"""Круг 18, части Б, В, Г (Z37, К21): правило принятия слоя без смягчения (`krug18_bvg_tabl.prinyatie`): ниже Г17д на full на всех непустых горизонтах, не выше на т2019 (допуск 1e-12), контроль выигрыша не даёт.
«Попробуй сломать»: перепутанный знак, равенство на full, допуск 1e-12 на границе, контроль с выигрышем, пустой слой на горизонте и на всех горизонтах, порядок слоёв в Г18бвг, Г18бвг при нуле и одном принятом слое, параметр, меняющийся внутри месяца."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug18_bvg_tabl as T

GOR = (1, 5, 22)


def mk(sl="G18_Es", full=(0.29, 0.59, 0.69), t19=(0.20, 0.30, 0.40), kont=(0.31, 0.61, 0.71), base=(0.30, 0.60, 0.70), tb=(0.20, 0.30, 0.40)):
    """REZ из Г17д (full `base`, т2019 `tb`) и одного слоя `sl` (его контроль — `kont`); остальные слои равны Г17д (пусты)."""
    rows = []
    for h, i in zip(GOR, range(3)):
        rows += [dict(h=h, period="full", pravilo="G17d", m17=base[i]), dict(h=h, period="T2019", pravilo="G17d", m17=tb[i])]
        for L, (_, v, k) in T.SLOI.items():
            on = v == sl
            rows += [dict(h=h, period="full", pravilo=v, m17=full[i] if on else base[i]), dict(h=h, period="T2019", pravilo=v, m17=t19[i] if on else tb[i]),
                     dict(h=h, period="full", pravilo=k, m17=kont[i] if on else base[i]), dict(h=h, period="T2019", pravilo=k, m17=tb[i])]
    return pd.DataFrame(rows)


IZM = {(L, h): True for L in T.SLOI for h in GOR}


def prn(df, izm=IZM, L="Es"):
    return T.prinyatie(df, izm)[L]


def test_prinyat_kogda_nizhe_na_full_ne_vyshe_na_t2019_kontrol_bez_vyigrysha():
    r = prn(mk())
    assert r["prinyat"] and r["ne_pust_na"] == [1, 5, 22] and "контроль без выигрыша" in r["prichina"]


def test_perepytannyj_znak_ne_prinyat():
    r = prn(mk(full=(0.31, 0.61, 0.71)))  # выше Г17д на full на всех горизонтах
    assert not r["prinyat"] and "на full не ниже Г17д: h1, h5, h22" in r["prichina"]


def test_ravenstvo_na_full_ne_nizhe_ne_prinyat_odin_gorizont():
    r = prn(mk(full=(0.30, 0.59, 0.69)))
    assert not r["prinyat"] and "на full не ниже Г17д: h1" in r["prichina"] and "h5" not in r["prichina"].split(";")[0]


def test_dopusk_1e12_na_t2019_na_granice():
    assert prn(mk(t19=(0.20 + 0.5e-12, 0.30, 0.40)))["prinyat"]  # в допуске
    r = prn(mk(t19=(0.20 + 2e-12, 0.30, 0.40)))
    assert not r["prinyat"] and "на т2019 выше Г17д: h1" in r["prichina"]
    assert prn(mk(t19=(0.19, 0.29, 0.39)))["prinyat"]  # ниже на т2019 — не мешает


def test_kontrol_s_vyigryshem_ne_prinyat_i_ravnyj_osnove_prinyat():
    r = prn(mk(kont=(0.31, 0.595, 0.71)))  # контроль ниже Г17д на h5
    assert not r["prinyat"] and "контроль дал выигрыш: h5" in r["prichina"]
    assert prn(mk(kont=(0.30, 0.60, 0.70)))["prinyat"]  # контроль не ниже Г17д (равен) — выигрыша нет
    assert not prn(mk(kont=(0.29, 0.59, 0.69)))["prinyat"]  # контроль равен слою — выигрыш есть


def test_pustoj_sloj_na_gorizonte_ne_trebuet_snizheniya_a_pustoj_na_vseh_ne_prinyat():
    df = mk(full=(0.30, 0.59, 0.69), kont=(0.30, 0.61, 0.71))
    assert prn(df, {**IZM, ("Es", 1): False})["prinyat"]  # на h1 слой пуст — не смотрим
    assert prn(df, {**IZM, ("Es", 1): False})["ne_pust_na"] == [5, 22]
    r = prn(df, {(L, h): False for L in T.SLOI for h in GOR})
    assert not r["prinyat"] and r["prichina"] == "слой пуст на всех горизонтах"


def test_sostav_poryadok_es_nk_zn_i_chislo_prinyatyh():
    df = mk()
    assert T.prinyatie(df, IZM)["sostav"] == ("Es",)
    df2 = df.copy()
    for v in ("G18_Nk", "G18_Zn"):
        df2.loc[(df2["pravilo"] == v) & (df2["period"] == "full"), "m17"] = df2.loc[(df2["pravilo"] == "G17d") & (df2["period"] == "full"), "m17"].to_numpy() - 0.01
    p = T.prinyatie(df2, IZM)
    assert p["sostav"] == ("Es", "Nk", "Zn")  # порядок цепочки, а не порядок строк


def panel(h):
    n = 6
    return pd.DataFrame(dict(date=pd.bdate_range("2020-01-02", periods=n), f_G17d=np.full(n, 1.0), f_G18_Nk=np.full(n, 2.0), f_G18_Zn=np.full(n, 3.0), f_G18_Es=np.full(n, 4.0), f_G18bvg=np.full(n, 9.0)))


def paneli(poz=True):
    R = {k: {h: dict(P=panel(h).drop(columns="f_G18bvg")) for h in GOR} for k in ("full", "T2019")}
    y = {h: dict(P=panel(h).drop(columns="f_G18bvg")) for h in GOR}
    return R, y


def test_g18bvg_ravno_g17d_pri_nule_i_sloyu_pri_odnom_prinyatom():
    R, y = paneli()
    T.dobavit_g18(R, y, dict(sostav=()))
    assert all((R[k][h]["P"]["f_G18bvg"] == 1.0).all() for k in R for h in GOR) and all((y[h]["P"]["f_G18bvg"] == 1.0).all() for h in GOR)
    R, y = paneli()
    T.dobavit_g18(R, y, dict(sostav=("Zn",)))
    assert all((R[k][h]["P"]["f_G18bvg"] == 3.0).all() for k in R for h in GOR) and all((y[h]["P"]["f_G18bvg"] == 3.0).all() for h in GOR)


def test_g18bvg_pri_dvuh_prinyatyh_beretsya_ryad_pereschyota():
    R, y = paneli()
    R2, y2 = {k: {h: dict(P=panel(h)) for h in GOR} for k in R}, {h: dict(P=panel(h)) for h in GOR}
    T.dobavit_g18(R, y, dict(sostav=("Es", "Zn")), R2, y2)
    assert all((R[k][h]["P"]["f_G18bvg"] == 9.0).all() for k in R for h in GOR) and all((y[h]["P"]["f_G18bvg"] == 9.0).all() for h in GOR)


def test_parametr_menyaetsya_vnutri_mesyaca_otkaz():
    d = pd.bdate_range("2020-01-02", periods=45)
    P = pd.DataFrame(dict(date=d, nk_beta=0.1, zn_beta=-0.1, es_p=1.0))
    Pf = {h: P.copy() for h in GOR}
    Pf[22].loc[3, "es_p"] = 2.0  # внутри января
    with pytest.raises(ValueError):
        T.parametry({h: Pf[h].assign(date=pd.bdate_range("2017-01-02", periods=45)) for h in GOR})
    Pf = {h: P.assign(date=pd.bdate_range("2017-01-02", periods=45)) for h in GOR}
    t = T.parametry(Pf)
    assert set(t["sloj"]) == {"Нк", "Зн", "Эс"} and len(t[t["sloj"] == "Нк"]) == 2 * 3 and not ((t["sloj"] == "Нк") & (t["h"] == 1)).any()  # Нк на h1 пуст
