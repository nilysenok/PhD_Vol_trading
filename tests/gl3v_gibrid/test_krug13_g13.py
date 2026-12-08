"""Круг 13 (Z23, К16): цепочка Г13 = Г7д с Уст и Ср на настоящих рядах (срез h5, 2018 год — гэпы IRAO и OGKB) и правило принятия. Без дополнения Г7д воспроизводит Г7п (до 1e-9); дополнение меняет прогноз только с первой строки гэпа нового события;
Г7п (столбцы панели) от дополнения не зависит; итог оценивается по всем строкам (мутация (г): исключённые Уст строки выпадают и из итога); «прогноз на d не меняется при подмене всех rv с tp > d и данных с датой > d» на настоящих рядах (2018 год после 09.07
и 2023 год); известные ответы правила принятия и критерия «выигрыша нет»."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import div_dop as DD, krug3_g3 as K3, krug6_g6 as G6, krug7_g7 as G7, krug13_g13 as G, krug13_tabl as T, metr, pravila_ust as PU


def srez(h, a, b):
    df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), "full")
    return df[(df["date"] >= a) & (df["date"] <= b)].reset_index(drop=True), cols


@pytest.fixture(scope="module")
def ktx():
    return DD.kontekst()


@pytest.fixture(scope="module")
def r5(ktx):
    df, cols = srez(5, "2018-01-02", "2019-06-28")
    return df, cols, G.schitat_h(5, df, cols, ktx), G.schitat_h(5, df, cols, DD.kontekst(dop=False))


def test_bez_dopolneniya_g7d_ravna_g7p_do_1e_9(r5):
    _, _, r, r0 = r5
    np.testing.assert_allclose(r0["F"]["G7d"], r0["F"]["G7p"], rtol=1e-9, atol=0)
    np.testing.assert_array_equal(r0["F"]["G7p"], r["F"]["G7p"])  # Г7п — столбцы панели — от дополнения не зависит


def test_dopolnenie_menyaet_prognoz_tolko_s_pervoj_stroki_gepa_novogo_sobytiya(r5):
    df, _, r, _ = r5
    d = r["d"]
    novye = (d["div_s_gap_tp"] != df["div_s_gap_tp"]).to_numpy()
    assert novye.sum() == 2 and set(d.loc[novye, "ticker"]) == {"IRAO", "OGKB"}  # h5: по одной строке на событие
    t0 = d.loc[novye, "date"].min()
    ran = (d["date"] < t0).to_numpy()
    np.testing.assert_allclose(r["F"]["G7d"][ran], r["F"]["G7p"][ran], rtol=1e-12, atol=0)  # до первой строки нового гэпа прогноз тот же
    assert (r["F"]["G7d"][novye] > r["F"]["G7p"][novye]).all() and np.abs(r["F"]["G7d"] / r["F"]["G7p"] - 1).max() > 1e-6


def test_vse_varianty_konechny_polozhitelny_i_na_vseh_strokah(r5):
    df, _, r, _ = r5
    assert set(r["F"]) == {"G7p", "G7d", "G13_Ust", "G13_Sr", "G13", "G13_Sr_k", "G13_Ust_k"}
    for k, v in r["F"].items():
        assert len(v) == len(df) and np.isfinite(v).all() and (v > 0).all(), k
    assert r["n_otm"] > 0 and np.abs(r["F"]["G13_Ust"] / r["F"]["G7d"] - 1).max() > 1e-3  # Уст действует
    assert (r["ekstra"]["c_sr"].sum() > 0) and (r["ekstra"]["m_sr"] != 1).any()  # Ср действует: есть флаги и множитель ≠ 1
    assert len(r["vesa"]) > 0 and {"P3", "P2_Wexp_ur", "P4_k3"} <= set(r["vesa"]["pravilo"])


def test_cepochka13_bez_flaga_ravna_cepochke_g7_i_sr_menyaet_tolko_stroki_flaga_bez_g2(r5):
    df, cols, r, _ = r5
    c = G6.kontekst(r["d"])
    E, E0 = G.ansambl(r["d"], cols, c)
    f, e = G.cepochka13(E, E0, c)
    np.testing.assert_array_equal(f, G7.cepochka7(E, E0, c, 1, 1)[0])
    fl = r["ekstra"]["c_sr"] == 1
    assert "m_sr" not in e
    f2, e2 = G.cepochka13(E, E0, c, fl)
    mk = fl & (c["gap"] == 0) & ~c["ex"]
    assert (e2["m_sr"][~mk] == 1).all() and (e2["m_sr"][mk] != 1).any()  # строки без флага, гэпа и выходных — множитель 1


def test_itog_po_vsem_strokam_i_mutaciya_g_isklyuchennye_vypadayut_iz_itoga(ktx, monkeypatch):
    df, cols = srez(1, "2018-01-02", "2018-12-31")
    P = G.schitat_panel(1, df, cols, ktx)["P"]
    otm = P["ust_otm"].to_numpy() == 1
    assert otm.sum() > 0 and P["f_G13_Ust"].notna().all()  # исключённые строки остаются в итоге
    L = metr.poteri(P, "f_G13_Ust")
    assert L.notna().sum() == len(P) and L[otm].notna().all()
    with monkeypatch.context() as mp:
        mp.setattr(PU, "maska_itoga", lambda n, o: ~o)  # мутант: исключённые строки выпадают и из итоговой оценки
        Pm = G.schitat_panel(1, df, cols, ktx)["P"]
    assert Pm["f_G13_Ust"].isna().sum() == otm.sum() and metr.poteri(Pm, "f_G13_Ust").notna().sum() < len(Pm)  # тест «итог по всем строкам» падает


# ---- утечка на настоящих рядах ------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("d, a, b, h", [("2018-09-14", "2018-01-02", "2019-12-31", 5), ("2023-03-16", "2022-04-01", "2023-12-29", 5), ("2023-03-16", "2022-04-01", "2023-12-29", 22)])
def test_utechka_nastoyashchie_ryady_prognoz_na_d_ne_menyaetsya(ktx, d, a, b, h):
    df, cols = srez(h, a, b)
    r = G.utechka(df, cols, ktx, (d,), h)
    assert r["utechka"] == 0.0 and r["aktiven"] == 1.0  # подмена идёт вхолостую только если слои действуют и набор отмеченных строк меняется


# ---- правило принятия -------------------------------------------------------------------------------------------------------------------------
def rez_df(kw=None):
    """REZ-строки M17 по вариантам G7d, G13_Ust, G13_Sr и контролям; kw — {(вариант, h, период): значение} поверх базы 1,0 (G7d), слои 0,9 (ниже), контроли 1,0."""
    kw, rows = kw or {}, []
    for h in (1, 5, 22):
        for per in ("full", "T2019"):
            for v, m in (("G7d", 1.0), ("G13_Ust", 0.9), ("G13_Sr", 0.9), ("G13_Ust_k", 1.0), ("G13_Sr_k", 1.0)):
                rows.append(dict(h=h, period=per, pravilo=v, m17=kw.get((v, h, per), m)))
    return pd.DataFrame(rows)


def test_ischez_ust_polovina_vyigrysha_sloya_sr_kontrol_ne_nizhe_g7d():
    assert T.ischez("Sr", 1.0, 0.9, 1.0) and T.ischez("Sr", 1.0, 0.9, 1.1) and not T.ischez("Sr", 1.0, 0.9, 0.99999)
    assert T.ischez("Ust", 1.0, 0.9, 0.96) and not T.ischez("Ust", 1.0, 0.9, 0.94) and not T.ischez("Ust", 1.0, 0.9, 0.95)  # выигрыш контроля меньше половины (0,05) выигрыша слоя (0,1)
    assert T.ischez("Ust", 1.0, 1.02, 0.9)  # слой выигрыша не дал — объяснять нечего (слой не принят и без контроля)


def test_prinyatie_full_nizhe_na_vseh_t2019_ne_vyshe_kontrol_bez_vyigrysha():
    r = rez_df()
    pr = T.prinyatie(r, T.kontrol(r))
    assert pr["Ust"]["prinyat"] and pr["Sr"]["prinyat"] and T.imya_g13p(pr) == "G13"
    r = rez_df({("G13_Sr", 5, "full"): 1.0})  # на h5 full не ниже (равно) — не принят
    pr = T.prinyatie(r, T.kontrol(r))
    assert not pr["Sr"]["prinyat"] and "h5" in pr["Sr"]["prichina"] and pr["Ust"]["prinyat"] and T.imya_g13p(pr) == "G13_Ust"
    r = rez_df({("G13_Ust", 22, "T2019"): 1.0 + 1e-11})  # на т2019 выше на 1e-11 (> допуска 1e-12) — не принят
    assert not T.prinyatie(r, T.kontrol(r))["Ust"]["prinyat"]
    r = rez_df({("G13_Ust", 22, "T2019"): 1.0 + 1e-13})  # в пределах допуска 1e-12 — принят
    assert T.prinyatie(r, T.kontrol(r))["Ust"]["prinyat"]
    r = rez_df({("G13_Sr_k", 1, "full"): 0.99})  # контроль дал выигрыш (ниже Г7д) — не принят
    pr = T.prinyatie(r, T.kontrol(r))
    assert not pr["Sr"]["prinyat"] and "контроль" in pr["Sr"]["prichina"]
    r = rez_df({("G13_Ust_k", 5, "full"): 0.94})  # контроль дал больше половины выигрыша слоя — не принят
    assert not T.prinyatie(r, T.kontrol(r))["Ust"]["prinyat"]
    r = rez_df({("G13_Ust", 1, "full"): 1.0, ("G13_Sr", 1, "full"): 1.0})
    pr = T.prinyatie(r, T.kontrol(r))
    assert T.imya_g13p(pr) == "G7d" and not pr["Ust"]["prinyat"] and not pr["Sr"]["prinyat"]  # ничего не принято — Г13п = Г7д
