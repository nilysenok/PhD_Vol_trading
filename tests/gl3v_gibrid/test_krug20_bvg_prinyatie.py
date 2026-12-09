"""Круг 20, части Б–Г (Z46, К23): правило принятия слоя (`krug20_bvg_tabl.prinyatie_sloya`, У-15) и сборка Г20 (`sborka`, чтение 7 `GATES_Z46.md`) на синтетике: известный ответ и «попробуй сломать» — перепутанный знак, пустой горизонт,
контроль с выигрышем, допуск 1e-12 на т2019; сборка не хуже каждого слоя отдельно на full на всех горизонтах, иначе слой с наибольшим выигрышем на h22."""
from __future__ import annotations

import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug20_bvg_tabl as T

HS = (1, 5, 22)
IZM = {(l, h): True for l in T.SLOI for h in HS}


def rez(l="cb", sloj_full=-1e-3, sloj_t19=-1e-3, kontrol_full=1e-3) -> pd.DataFrame:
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
    r = T.prinyatie_sloya(rez("ek", sloj_full=+1e-3), IZM, "ek")
    assert r["prinyat"] is False and "на full не ниже Г19д: h1, h5, h22" in r["prichina"]


def test_ne_prinyat_esli_t2019_vyshe_osnovy_bolshe_dopuska_i_prinyat_v_dopuske():
    assert T.prinyatie_sloya(rez(sloj_t19=+1e-9), IZM, "cb")["prinyat"] is False
    assert T.prinyatie_sloya(rez(sloj_t19=+1e-13), IZM, "cb")["prinyat"] is True


def test_ne_prinyat_esli_kontrol_dal_vyigrysh_i_prinyat_esli_kontrol_ravnyj_osnove():
    r = T.prinyatie_sloya(rez("sg2", kontrol_full=-1e-6), IZM, "sg2")
    assert r["prinyat"] is False and "контроль дал выигрыш" in r["prichina"]
    assert T.prinyatie_sloya(rez("sg2", kontrol_full=0.0), IZM, "sg2")["prinyat"] is True


def test_pustoj_sloj_ne_prinyat_i_pustoj_gorizont_ne_uchityvaetsya_i_slojj_ne_putaetsya_s_drugim():
    assert T.prinyatie_sloya(rez(), {k: False for k in IZM}, "cb")["prinyat"] is False
    r = rez()
    r.loc[(r["pravilo"] == T.IMYA["cb"]) & (r["h"] == 22), "m17"] = 1.0 + 5e-3  # на h22 слой выше основы, но пуст там — не считается
    assert T.prinyatie_sloya(r, {("cb", 1): True, ("cb", 5): True, ("cb", 22): False}, "cb")["prinyat"] is True
    assert T.prinyatie_sloya(r, IZM, "cb")["prinyat"] is False
    with pytest.raises(IndexError):
        T.prinyatie_sloya(rez("cb"), IZM, "ek")  # строк слоя Эк в таблице нет — не принимается молча


# ---- сборка Г20 ------------------------------------------------------------------------------------------------------------------------------------
def sborka(m17: dict, prin: tuple, monkeypatch) -> dict:
    """`sborka` на заданных М17 full: m17[(h, имя)] — по умолчанию Г19д = 1; ряды в панели не нужны."""
    monkeypatch.setattr(T, "m17_per", lambda P, col, per: m17.get((P, col[2:]), 1.0))
    return T.sborka({h: h for h in HS}, prin)


def M(cb=-1e-3, ek=-1e-3, sg2=-1e-3, kombi=None) -> dict:
    """М17 full: слои — 1 + приращение; сочетание `kombi` {(имя): приращение} по всем горизонтам."""
    m = {(h, T.IMYA[l]): 1.0 + v for h in HS for l, v in (("cb", cb), ("ek", ek), ("sg2", sg2))}
    m |= {(h, n): 1.0 + v for h in HS for n, v in (kombi or {}).items()}
    return m


def test_nichego_ne_prinyato_g20_ravno_g19d_i_odin_sloj_beretsya_kak_est(monkeypatch):
    assert sborka(M(), (), monkeypatch)["imya"] == "G19d"
    assert sborka(M(), ("ek",), monkeypatch)["imya"] == "G20b_ek"


def test_dva_sloya_sborka_ne_huzhe_kazhdogo_vhodit_sochetanie(monkeypatch):
    s = sborka(M(kombi={"K_cb_ek": -2e-3}), ("cb", "ek"), monkeypatch)
    assert s["imya"] == "K_cb_ek" and s["ne_huzhe"] is True
    assert sborka(M(kombi={"K_cb_ek": -1e-3 + 1e-13}), ("cb", "ek"), monkeypatch)["imya"] == "K_cb_ek"  # в допуске 1e-12


def test_sborka_huzhe_sloya_hotya_by_na_odnom_gorizonte_vhodit_odin_sloj_s_naibolshim_vyigryshem_na_h22(monkeypatch):
    m = M(cb=-1e-3, ek=-3e-3, kombi={"K_cb_ek": -2e-3})  # сочетание лучше Цб, но хуже Эк на всех горизонтах
    s = sborka(m, ("cb", "ek"), monkeypatch)
    assert s["imya"] == "G20b_ek" and s["ne_huzhe"] is False and s["vyigrysh_h22"]["ek"] > s["vyigrysh_h22"]["cb"]
    m = M(cb=-3e-3, ek=-1e-3, kombi={"K_cb_ek": -2e-3})
    assert sborka(m, ("cb", "ek"), monkeypatch)["imya"] == "G20b_cb"
    m = M(kombi={"K_cb_ek": -2e-3}) | {(22, "K_cb_ek"): 1.0 - 0.5e-3}  # на h22 сочетание хуже слоёв, на h1 и h5 лучше — проверка на всех горизонтах
    assert sborka(m, ("cb", "ek"), monkeypatch)["ne_huzhe"] is False
    m = M(kombi={"K_cb_ek": -1e-3 + 1e-9})  # хуже на 1e-9 > допуска
    assert sborka(m, ("cb", "ek"), monkeypatch)["ne_huzhe"] is False


def test_tri_sloya_sochetanie_cb_ek_sg2(monkeypatch):
    assert sborka(M(kombi={"K_cb_ek_sg2": -4e-3}), ("cb", "ek", "sg2"), monkeypatch)["imya"] == "K_cb_ek_sg2"
    assert sborka(M(kombi={"K_cb_sg2": -2e-3}), ("cb", "sg2"), monkeypatch)["imya"] == "K_cb_sg2"
