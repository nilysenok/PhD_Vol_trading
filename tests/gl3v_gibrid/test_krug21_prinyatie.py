"""Круг 21 (Z48, К24): правило принятия слоя (`krug21_tabl.prinyatie_sloya`, У-15) и сборка Г21 (`sborka`, чтение 7 `GATES_Z48.md`) на синтетике: известный ответ и «попробуй сломать» — перепутанный знак, пустой горизонт (Ог на h1), контроль с выигрышем,
допуск 1e-12 на т2019; сборка не хуже каждого слоя отдельно на full на всех горизонтах, иначе слой с наибольшим выигрышем на h22; состав второй части (`kandidaty`); столбцы Г21 (`ustanovit_g21`)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug21_tabl as T

HS = (1, 5, 22)
IZM = {(l, h): True for l in T.SLOI for h in HS}


def rez(l="ogsh", sloj_full=-1e-3, sloj_t19=-1e-3, kontrol_full=1e-3) -> pd.DataFrame:
    """М17: Г19д = 1 на всех срезах; слой l — Г19д + приращение; контроль — Г19д + приращение (full)."""
    rows = []
    for h in HS:
        for per in ("full", "T2019"):
            rows += [dict(pravilo="G19d", h=h, period=per, m17=1.0), dict(pravilo=T.IMYA[l], h=h, period=per, m17=1.0 + (sloj_full if per == "full" else sloj_t19)), dict(pravilo=T.KONTROL[l], h=h, period=per, m17=1.0 + kontrol_full)]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("l", T.SLOI)
def test_prinyat_kogda_full_nizhe_t2019_ne_vyshe_kontrol_bez_vyigrysha(l):
    assert T.prinyatie_sloya(rez(l), IZM, l)["prinyat"] is True


def test_ne_prinyat_esli_znak_perepuntan_full_vyshe():
    r = T.prinyatie_sloya(rez("lpsh", sloj_full=+1e-3), IZM, "lpsh")
    assert r["prinyat"] is False and "на full не ниже Г19д: h1, h5, h22" in r["prichina"]


def test_ne_prinyat_esli_full_ravno_osnove_strogo_nizhe():
    assert T.prinyatie_sloya(rez(sloj_full=0.0), IZM, "ogsh")["prinyat"] is False


def test_ne_prinyat_esli_t2019_vyshe_osnovy_bolshe_dopuska_i_prinyat_v_dopuske():
    assert T.prinyatie_sloya(rez(sloj_t19=+1e-9), IZM, "ogsh")["prinyat"] is False
    assert T.prinyatie_sloya(rez(sloj_t19=+1e-13), IZM, "ogsh")["prinyat"] is True


def test_ne_prinyat_esli_kontrol_dal_vyigrysh_i_prinyat_esli_kontrol_ravnyj_osnove():
    r = T.prinyatie_sloya(rez("ogu", kontrol_full=-1e-6), IZM, "ogu")
    assert r["prinyat"] is False and "контроль дал выигрыш" in r["prichina"]
    assert T.prinyatie_sloya(rez("ogu", kontrol_full=0.0), IZM, "ogu")["prinyat"] is True


def test_og_pustoj_na_h1_ne_uchityvaetsya_i_pustoj_slojj_ne_prinyat():
    r = rez("ogsh")
    r.loc[(r["pravilo"] == T.IMYA["ogsh"]) & (r["h"] == 1), "m17"] = 1.0 + 5e-3  # на h1 слой выше основы, но пуст там — не считается
    izm = {**IZM, ("ogsh", 1): False}
    assert T.prinyatie_sloya(r, izm, "ogsh")["prinyat"] is True
    assert T.prinyatie_sloya(r, IZM, "ogsh")["prinyat"] is False
    assert T.prinyatie_sloya(rez(), {k: False for k in IZM}, "ogsh")["prinyat"] is False
    with pytest.raises(IndexError):
        T.prinyatie_sloya(rez("ogsh"), IZM, "lpsh")  # строк слоя Лп-ш в таблице нет — не принимается молча


# ---- сборка Г21 -----------------------------------------------------------------------------------------------------------------------------------
def sborka(m17: dict, prin: tuple, monkeypatch) -> dict:
    """`sborka` на заданных М17 full: m17[(h, имя)] — по умолчанию Г19д = 1; ряды в панели не нужны."""
    monkeypatch.setattr(T, "m17_per", lambda P, col, per: m17.get((P, col[2:]), 1.0))
    return T.sborka({h: h for h in HS}, dict(prin=prin))


def M(ogsh=-1e-3, ogu=-1e-3, lpsh=-1e-3, kombi=None) -> dict:
    """М17 full: слои — 1 + приращение; сборка `kombi` {имя: приращение} по всем горизонтам."""
    m = {(h, T.IMYA[l]): 1.0 + v for h in HS for l, v in (("ogsh", ogsh), ("ogu", ogu), ("lpsh", lpsh))}
    return m | {(h, n): 1.0 + v for h in HS for n, v in (kombi or {}).items()}


def test_nichego_ne_prinyato_g21_ravno_g19d_i_odin_sloj_beretsya_kak_est(monkeypatch):
    assert sborka(M(), (), monkeypatch)["sostav"] == ()
    assert sborka(M(), ("lpsh",), monkeypatch)["sostav"] == ("lpsh",)


def test_dva_sloya_sborka_ne_huzhe_kazhdogo_vhodit_sochetanie(monkeypatch):
    s = sborka(M(kombi={"K_ogsh_lpsh": -2e-3}), ("ogsh", "lpsh"), monkeypatch)
    assert s["sostav"] == ("ogsh", "lpsh") and s["ne_huzhe"] is True
    assert sborka(M(kombi={"K_ogsh_lpsh": -1e-3 + 1e-13}), ("ogsh", "lpsh"), monkeypatch)["sostav"] == ("ogsh", "lpsh")  # в допуске 1e-12


def test_sborka_huzhe_sloya_vhodit_odin_sloj_s_naibolshim_vyigryshem_na_h22(monkeypatch):
    m = M(ogsh=-1e-3, lpsh=-3e-3, kombi={"K_ogsh_lpsh": -2e-3})  # сборка лучше Ог-ш, но хуже Лп-ш на всех горизонтах
    s = sborka(m, ("ogsh", "lpsh"), monkeypatch)
    assert s["sostav"] == ("lpsh",) and s["ne_huzhe"] is False and s["vyigrysh_h22"]["lpsh"] > s["vyigrysh_h22"]["ogsh"]
    assert sborka(M(ogsh=-3e-3, lpsh=-1e-3, kombi={"K_ogsh_lpsh": -2e-3}), ("ogsh", "lpsh"), monkeypatch)["sostav"] == ("ogsh",)
    m = M(kombi={"K_ogsh_lpsh": -2e-3}) | {(22, "K_ogsh_lpsh"): 1.0 - 0.5e-3}  # на h22 сборка хуже слоёв, на h1 и h5 лучше — проверка на всех горизонтах
    assert sborka(m, ("ogsh", "lpsh"), monkeypatch)["ne_huzhe"] is False
    assert sborka(M(kombi={"K_ogsh_lpsh": -1e-3 + 1e-9}), ("ogsh", "lpsh"), monkeypatch)["ne_huzhe"] is False  # хуже на 1e-9 > допуска


def test_og_sh_i_og_u_vmeste_i_tri_sloya_nazvanie_sborki(monkeypatch):
    assert sborka(M(kombi={"K_ogsh_ogu": -2e-3}), ("ogsh", "ogu"), monkeypatch)["sostav"] == ("ogsh", "ogu")
    assert sborka(M(kombi={"K_ogsh_ogu_lpsh": -4e-3}), ("ogsh", "ogu", "lpsh"), monkeypatch)["sostav"] == ("ogsh", "ogu", "lpsh")


def test_kandidaty_vtoroj_chasti(monkeypatch):
    monkeypatch.setattr(T, "m17_per", lambda P, col, per: {"f_G19d": 1.0, "f_G21_ogsh": 1.0 - 1e-3, "f_G21_lpsh": 1.0 - 3e-3}[col])
    P = {22: 22}
    assert T.kandidaty(P, ()) == [] and T.kandidaty(P, ("ogsh",)) == [("ogsh",)]
    assert T.kandidaty(P, ("ogsh", "lpsh")) == [("ogsh", "lpsh"), ("lpsh",)]  # сборка и слой с наибольшим выигрышем на h22


def test_ustanovit_g21_stolbcy_i_ochistka():
    P = pd.DataFrame(dict(f_G19d=[1.0, 2.0], f_K_ogsh=[3.0, 4.0], f_Kr_ogsh=[5.0, 6.0], f_Sr_ogsh=[7.0, 8.0], f_G21_ogsh=[3.0, 4.0]))
    T.ustanovit_g21(P, dict(sostav=("ogsh",)))
    assert P["f_G21"].tolist() == [3.0, 4.0] and P["f_G21r"].tolist() == [5.0, 6.0] and P["f_S21r"].tolist() == [7.0, 8.0] and not [c for c in P if c.startswith(("f_K_", "f_Kr_", "f_Sr_"))]
    Q = pd.DataFrame(dict(f_G19d=[1.0, 2.0]))
    T.ustanovit_g21(Q, dict(sostav=()))
    np.testing.assert_array_equal(Q["f_G21"], Q["f_G19d"])  # ничего не принято — Г21 = Г19д побитно
    assert "f_G21r" not in Q
