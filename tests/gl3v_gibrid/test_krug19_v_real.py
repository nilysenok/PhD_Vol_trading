"""Круг 19, часть В (Z40, К22): настоящие ряды. Г18д этого кода воспроизводит ряды круга 18 (T2019 h5, h22 — до 1e-9, побитно); слои без ячейки равны Г18д побитно; слои действуют и отличаются друг от друга;
множитель слоя постоянен в месяце и не меняет g² (Э − Э⁰ не тронуто); контроль — другой ряд; Г19в-алиас при «принят никто» равен Г18д; параметры правила принятия — известные ответы на синтетике (в том числе перепутанный знак)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug19_v as K, krug19_v_tabl as T, obem as OB


@pytest.fixture(scope="module")
def P():
    return OB.priznak(OB.dnevnoj_obem())


@pytest.fixture(scope="module")
def pan5(P):
    return K.zadacha((5, "T2019", P, None))["P"]


def test_g18d_vosproizvodit_ryad_kruga_18_t2019_h5_h22(pan5, P):
    for h, Q in ((5, pan5), (22, K.zadacha((22, "T2019", P, None))["P"])):
        Q = Q[Q["date"].dt.year == 2019]
        old = pd.read_parquet(K.K18_D / f"G18d_T2019_h{h}.parquet")
        assert len(old) == len(Q) and (old["ticker"].to_numpy() == Q["ticker"].to_numpy()).all() and (old["date"].to_numpy() == Q["date"].to_numpy()).all()
        assert np.abs(Q["f_G18d"].to_numpy() / old["f"].to_numpy() - 1).max() < 1e-9


def test_sloi_bez_yachejki_ravny_g18d_pobitovo():
    assert K.sloj_bez_yachejki(5, "T2019") == 0.0


def test_sloi_dejstvuyut_kontrol_drugoj_ryad_i_g2_ne_tronut(pan5):
    Q = pan5
    for L in ("pso", "obo"):
        assert np.abs(Q[f"f_G19v_{L}"] / Q["f_G18d"] - 1).max() > 1e-3 and np.abs(Q[f"f_G19v_{L}_k"] - Q[f"f_G19v_{L}"]).max() > 0
        mes = pd.DataFrame(dict(m=Q[f"{L}_m"], mes=Q["date"].dt.to_period("M"), y=Q[f"{L}_yach"], t=Q["ticker"])).query("y > 0").groupby(["mes", "y"])["m"].nunique()
        assert (mes == 1).all()  # множитель ячейки постоянен в месяце и общий для бумаг
        assert (Q.loc[Q[f"{L}_yach"] == 0, f"{L}_m"] == 1).all()


def test_slojy_otlichayutsya_ot_ishodnyh_mnozhitelej(pan5):
    for L in ("pso", "obo"):
        s = pan5[pan5[f"{L}_yach"] > 0]
        assert np.abs(s[f"{L}_m"] - s[f"{L}_m_ish"]).max() > 0.01


def test_alias_g19v_prinyat_nikto_ravno_g18d(pan5):
    Q = pan5.copy()
    K.aliasy(Q, (), None)
    assert (Q["f_G19v"] == Q["f_G18d"]).all()
    K.aliasy(Q, ("Pso",), None)
    assert (Q["f_G19v"] == Q["f_G19v_pso"]).all()


# ---- правило принятия: известные ответы -----------------------------------------------------------------------------------------------------
def rez(osn, sloj, kontrol, t19=None):
    """Синтетический REZ: М17 Г18д, слоя `a` и контроля по горизонтам и срезам (`sloj`, `kontrol` — число или dict {(h, период): число})."""
    rows = []
    for h in (1, 5, 22):
        for per in ("full", "T2019"):
            f = lambda v: v[(h, per)] if isinstance(v, dict) else v
            rows += [dict(pravilo="G18d", h=h, period=per, m17=osn), dict(pravilo="G19v_pso", h=h, period=per, m17=f(sloj)), dict(pravilo="G19v_pso_k", h=h, period=per, m17=f(kontrol))]
    return pd.DataFrame(rows)


IZM = {("Pso", h): True for h in (1, 5, 22)}


def test_prinyatie_slabyj_sloj_prinyat():
    assert T.prinyatie(rez(0.5, 0.49, 0.51), IZM, "Pso")["prinyat"]


def test_prinyatie_perepytannyj_znak_ne_prinimaet():
    assert not T.prinyatie(rez(0.5, 0.51, 0.51), IZM, "Pso")["prinyat"]  # слой хуже основы на full
    assert not T.prinyatie(rez(0.5, 0.5, 0.51), IZM, "Pso")["prinyat"]  # равенство — не «ниже»


def test_prinyatie_t2019_vyshe_dopusk_1e12():
    s = {(h, p): (0.49 if p == "full" else 0.5 + 5e-13) for h in (1, 5, 22) for p in ("full", "T2019")}
    assert T.prinyatie(rez(0.5, s, 0.51), IZM, "Pso")["prinyat"]  # в пределах допуска 1e-12
    s2 = {(h, p): (0.49 if p == "full" else 0.5 + 1e-9) for h in (1, 5, 22) for p in ("full", "T2019")}
    r = T.prinyatie(rez(0.5, s2, 0.51), IZM, "Pso")
    assert not r["prinyat"] and "т2019" in r["prichina"]


def test_prinyatie_kontrol_s_vyigryshem_ne_prinimaet_i_pustoj_sloj_ne_prinyat():
    r = T.prinyatie(rez(0.5, 0.49, 0.48), IZM, "Pso")
    assert not r["prinyat"] and "контроль" in r["prichina"]
    r = T.prinyatie(rez(0.5, 0.5, 0.5), {("Pso", h): False for h in (1, 5, 22)}, "Pso")
    assert not r["prinyat"] and "пуст" in r["prichina"]


def test_prinyatie_pustoj_gorizont_ne_uchityvaetsya():
    s = {(h, p): (0.6 if h == 22 else 0.49) for h in (1, 5, 22) for p in ("full", "T2019")}
    izm = IZM | {("Pso", 22): False}
    assert T.prinyatie(rez(0.5, s, 0.51), izm, "Pso")["prinyat"]  # на h22 слой пуст — горизонт не смотрим
    assert not T.prinyatie(rez(0.5, s, 0.51), IZM, "Pso")["prinyat"]
