"""Круг 22 (Z49, К25): правило принятия слоя (`krug22_tabl.prinyatie_sloya`, У-15, не смягчено) и сборка Г22 (`kandidaty`, `sborka`) на таблицах с известным ответом.
Принят: ниже Г21 на full (строго) на всех непустых горизонтах, не выше на т2019 (допуск 1e-12), контроль выигрыша не даёт (М17 контроля на full не ниже М17 Г21). Не принят — по каждой причине отдельно (перепутанный знак, равенство на full, т2019 выше на 2e-12, выигрыш контроля, пустой слой).
Сборка: несколько принятых — сборка, если не хуже каждого слоя отдельно на full на всех горизонтах, иначе слой с наибольшим суммарным выигрышем на full по трём горизонтам."""
from __future__ import annotations

import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug22_tabl as T

G = {1: 0.30, 5: 0.56, 22: 0.66}  # М17 Г21 на full
G19 = {1: 0.22, 5: 0.33, 22: 0.39}  # М17 Г21 на т2019
IZM = {(l, h): True for l in T.SLOI for h in (1, 5, 22)}


def rez(layer: str, full: dict, t19: dict, kontrol: dict) -> pd.DataFrame:
    """REZ-подобная таблица: Г21, слой и его контроль по горизонтам; `full`, `t19`, `kontrol` — приращения к Г21 (М17 слоя − М17 Г21)."""
    rows = []
    for h in (1, 5, 22):
        rows += [dict(pravilo="G21", h=h, period="full", m17=G[h]), dict(pravilo="G21", h=h, period="T2019", m17=G19[h]),
                 dict(pravilo=T.IMYA[layer], h=h, period="full", m17=G[h] + full[h]), dict(pravilo=T.IMYA[layer], h=h, period="T2019", m17=G19[h] + t19[h]),
                 dict(pravilo=T.KONTROL[layer], h=h, period="full", m17=G[h] + kontrol[h])]
    return pd.DataFrame(rows)


OK = dict(full={1: -0.001, 5: -0.002, 22: -0.003}, t19={1: 0.0, 5: -1e-4, 22: 1e-13}, kontrol={1: 0.01, 5: 0.0, 22: 0.02})


def prin(layer="ohsh", izm=None, **kw):
    return T.prinyatie_sloya(rez(layer, **(OK | kw)), IZM if izm is None else izm, layer)


def test_prinyat_pri_vseh_usloviyah_dopusk_1e_12_na_t2019_i_raven_kontrol():
    r = prin()
    assert r["prinyat"] is True and r["ne_pust_na"] == [1, 5, 22] and "ниже Г21" in r["prichina"]


@pytest.mark.parametrize("full, h", [({1: -0.001, 5: 0.0, 22: -0.003}, 5), ({1: -0.001, 5: -0.002, 22: 0.001}, 22), ({1: 0.002, 5: -0.002, 22: -0.003}, 1)])
def test_ne_prinyat_esli_na_full_ne_nizhe_ravenstvo_i_perepyutannyj_znak(full, h):
    r = prin(full=full)
    assert r["prinyat"] is False and f"на full не ниже Г21: h{h}" in r["prichina"]


def test_ne_prinyat_esli_na_t2019_vyshe_bolshe_dopuska():
    r = prin(t19={1: 0.0, 5: 2e-12, 22: 0.0})
    assert r["prinyat"] is False and "на т2019 выше Г21: h5" in r["prichina"]


def test_ne_prinyat_esli_kontrol_dal_vyigrysh_perepyutannyj_znak():
    r = prin(kontrol={1: 0.01, 5: -1e-6, 22: 0.02})
    assert r["prinyat"] is False and "контроль дал выигрыш: h5" in r["prichina"]


def test_pustoj_gorizont_ne_proveryaetsya_pustoj_vezde_ne_prinyat():
    izm = IZM | {("ohsh", 5): False}
    assert prin(izm=izm, full={1: -0.001, 5: 0.5, 22: -0.003})["prinyat"] is True  # h5 пуст: его плохие числа не считаются
    r = prin(izm={(l, h): False for l in T.SLOI for h in (1, 5, 22)})
    assert r["prinyat"] is False and "слой пуст на всех горизонтах" in r["prichina"]


def panel(**v):
    return {h: {f"f_{k}": x[h] for k, x in v.items()} for h in (1, 5, 22)}


def fake_m17(monkeypatch):
    monkeypatch.setattr(T, "m17_per", lambda P, col, per: P[col])


def test_kandidaty_bez_prinyatyh_odin_i_neskolko(monkeypatch):
    fake_m17(monkeypatch)
    Pf = panel(G21=G, G22_ohsh={1: 0.299, 5: 0.559, 22: 0.659}, G22_ohn={1: 0.2995, 5: 0.5595, 22: 0.6595}, G22_rssh=G)
    assert T.kandidaty(Pf, ()) == [] and T.kandidaty(Pf, ("ohn",)) == [("ohn",)]
    assert T.kandidaty(Pf, ("ohsh", "ohn")) == [("ohsh", "ohn"), ("ohsh",)]  # сборка и слой с наибольшим суммарным выигрышем (0,003 против 0,0015)
    assert T.vyigrysh(Pf, ("ohsh", "ohn")) == pytest.approx({"ohsh": 0.003, "ohn": 0.0015})


def test_sborka_vhodit_esli_ne_huzhe_kazhdogo_inache_luchshij_sloj(monkeypatch):
    fake_m17(monkeypatch)
    sl = dict(G21=G, G22_ohsh={1: 0.299, 5: 0.559, 22: 0.659}, G22_ohn={1: 0.2995, 5: 0.5595, 22: 0.6595})
    dec = dict(prin=("ohsh", "ohn"))
    horosho = T.sborka(panel(**sl, K_ohsh_ohn={1: 0.2985, 5: 0.5585, 22: 0.6585}), dec)
    assert horosho["sostav"] == ("ohsh", "ohn") and horosho["ne_huzhe"] is True
    plohoj = T.sborka(panel(**sl, K_ohsh_ohn={1: 0.2985, 5: 0.5585, 22: 0.6595}), dec)  # на h22 хуже слоя ohsh (0,659)
    assert plohoj["sostav"] == ("ohsh",) and plohoj["ne_huzhe"] is False and "сборка хуже" in plohoj["slovami"]
    assert T.sborka(panel(**sl), dict(prin=("ohn",)))["sostav"] == ("ohn",)
    pust = T.sborka(panel(**sl), dict(prin=()))
    assert pust["sostav"] == () and "Г22 = Г21" in pust["slovami"]


def test_ustanovit_g22_bez_prinyatyh_ravno_g21_pobitno_i_stolbcy_sborok_ubrany():
    P = pd.DataFrame(dict(f_G21=[1.0, 2.0], f_K_ohsh=[3.0, 4.0], f_Kr_ohsh=[5.0, 6.0], f_Sr_ohsh=[7.0, 8.0]))
    T.ustanovit_g22(P, dict(sostav=()))
    assert list(P) == ["f_G21", "f_G22"] and (P["f_G22"] == P["f_G21"]).all()
    P = pd.DataFrame(dict(f_G21=[1.0, 2.0], f_K_ohsh=[3.0, 4.0], f_Kr_ohsh=[5.0, 6.0], f_Sr_ohsh=[7.0, 8.0]))
    T.ustanovit_g22(P, dict(sostav=("ohsh",)))
    assert list(P) == ["f_G21", "f_G22", "f_G22r", "f_S22r"] and P["f_G22"].tolist() == [3.0, 4.0] and P["f_G22r"].tolist() == [5.0, 6.0] and P["f_S22r"].tolist() == [7.0, 8.0]
