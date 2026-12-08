"""Круг 6 (Z09, К09): цепочка Г6 = Ку(В3(ДВ(Э+(Д(пул))))) — состав вариантов на синтетике, «прогноз на d не меняется при подмене будущего» (синтетика и настоящие ряды, две даты 2025 года,
одна — выходная сессия), мутации на уровне цепочки; правило принятия слоёв, Г5п против круга 5, таблицы, реестры, свод листа k6."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug1 as K1, krug5_g5 as G5, krug6_g6 as G, krug6_tabl as T, metr, pravila_dv as DV, pravila_ku as KU, pravila_p as PP, pravila_v as V, pravila_v2 as V2, pravila_v3 as V3, smes as S, svod_reestrov as SV
from tests.gl3v_gibrid.test_krug5_g5 import sint_df


@lru_cache(maxsize=None)
def sint_g():
    df, cols, cal = sint_df()
    return df, cols, cal, G.schitat_h(1, df, cols)


# ---- состав цепочки ---------------------------------------------------------------------------------------------------------------------------
def test_cepochka_poryadok_sloev_i_sostav_variantov():
    df, cols, cal, r = sint_g()
    F, c = r["F"], G.kontekst(df)
    E, E0, yach, a, ex = F["Eplus"], F["Eplus0"], c["yach"], c["a"], c["ex"]
    dv = DV.maska(c["gap"], yach)
    assert dv.sum() >= 3

    def sloj(f, dvm=None, v3=False):  # слой множителей и порядок ДВ
        m = V3.mnozhiteli_v3(*a, f, c["vyh_d"], c["vyh_tp"], dvm, podyach=v3)["m"]
        return DV.primenit(m, f, E0, c["g2"], np.zeros(len(f), bool) if dvm is None else dvm)

    ku = lambda f: KU.sloj_ku(a[1], a[2], a[3], f, ex)["F"]  # noqa: E731
    v2 = E * V2.mnozhiteli_bumag(*a, E, yach)[0]
    ozhid = {"G5p": v2, "G6_DV": sloj(E, dv), "G6_V3": sloj(E, None, True), "G6_KU": ku(v2), "G6_DV_V3": sloj(E, dv, True), "G6_DV_KU": ku(sloj(E, dv)), "G6_V3_KU": ku(sloj(E, None, True)), "G6": ku(sloj(E, dv, True))}
    assert set(ozhid) == set(T.SOSTAVY)
    for nm, f in ozhid.items():
        np.testing.assert_allclose(F[nm], f, rtol=1e-12, err_msg=nm)
    np.testing.assert_allclose(F["G5p_KU_k"], KU.sloj_ku(a[1], a[2], a[3], v2, ex, True)["F"], rtol=1e-12)
    np.testing.assert_allclose(F["G6_k"], KU.sloj_ku(a[1], a[2], a[3], sloj(E, dv, True), ex, True)["F"], rtol=1e-12)
    assert np.abs(F["G5p_KU_k"] / F["G6_KU"] - 1).max() > 1e-6 and np.abs(F["G6_k"] / F["G6"] - 1).max() > 1e-6  # контроль — другие метки, другой прогноз
    assert (F["G6_DV"][yach == 0] == F["G5p"][yach == 0]).all() and (F["G6_V3"][yach == 0] == F["G5p"][yach == 0]).all()  # ячейка (0,0) не меняется
    assert (F["G6"][ex] == F["G6_DV_V3"][ex]).all() and (F["G6_KU"][ex] == F["G5p"][ex]).all()  # строки выходных сессий: Ку не меняет
    r5 = G5.schitat_h(1, df, cols)
    assert (F["G5p"] == r5["F"]["G5_E"]).all()  # Г5п — Э+ под В2 круга 5 побитово


def test_vse_varianty_polozhitelny_i_konechny_i_ekstra():
    df, cols, cal, r = sint_g()
    for k, v in r["F"].items():
        assert np.isfinite(v).all() and (v > 0).all(), k
    assert {"v_m", "v_kod", "v_m_ob", "v_dv", "ku_m", "ku_n", "ku_g"} <= set(r["ekstra"]) and r["ekstra"]["v_dv"].sum() >= 3
    P = G.panel(df, r)
    assert {"div_s_gap_tp", "div_s_g2", "f_G6", "f_G6_k"} <= set(P)


def test_mutacii_na_urovne_cepochki_menyayut_prognoz(monkeypatch):
    df, cols, cal, r = sint_g()
    dv = DV.maska(df["div_s_gap_tp"], V.nomer_yacheyki(df["vyh_d"], df["vyh_tp"]))
    for nm, mut, key in (("б", lambda mp: mp.setattr(DV, "formula", lambda m, E0, g2: np.asarray(m, float) * (np.asarray(E0, float) + np.asarray(g2, float))), "G6_DV"),
                         ("в", lambda mp: mp.setattr(DV, "tp_ocenki", lambda tp, iskl: np.array(tp, "datetime64[ns]")), "G6_DV"),
                         ("г", lambda mp: mp.setattr(KU, "normirovka", lambda sg, sa: sg), "G6_KU")):
        with monkeypatch.context() as mp:
            mut(mp)
            r2 = G.schitat_h(1, df, cols)
        assert np.abs(r2["F"][key] / r["F"][key] - 1).max() > 1e-6, nm
        assert (r2["F"]["G5p"] == r["F"]["G5p"]).all()  # Г5п мутации не затрагивают
    assert dv.sum() >= 3


# ---- утечка -----------------------------------------------------------------------------------------------------------------------------------
def test_utechka_sintetika_net_i_mutaciya_a_vidna(monkeypatch):
    df, cols, cal, _ = sint_g()
    daty = [cal[153], cal[230]]  # первая — сессия выходного дня (vyh_d = 1)
    assert df.loc[df["date"] == cal[153], "vyh_d"].iloc[0] == 1.0
    assert G.utechka(df, cols, daty) == 0.0  # прогноз на d не меняется при подмене всех rv с tp > d и признаков, рядов пула с date > d
    with monkeypatch.context() as mp:  # (а) в оценку входят строки с tp до d + 30 дней
        mp.setattr(S, "chislo_izvestnyh", lambda tp, d: np.searchsorted(tp, np.asarray(d) + np.timedelta64(30, "D"), side="right"))
        assert G.utechka(df, cols, daty) > 1e-9


def test_utechka_nastoyashchie_ryady_dve_daty_2025_i_mutaciya_a(monkeypatch):
    base = real_base()
    sl = base[(base["date"] >= G.OKNO_CEP[0]) & (base["date"] <= G.OKNO_CEP[1])]
    d0 = pd.Timestamp(G.TOCHKI_UTECHKI[0])
    assert d0.dayofweek == 5 and ((sl["vyh_d"] == 1) | (sl["vyh_tp"] == 1)).sum() > 100  # первая точка — суббота (сессия выходного дня)
    dv = DV.maska(sl["div_s_gap_tp"], V.nomer_yacheyki(sl["vyh_d"], sl["vyh_tp"]))
    assert (sl.loc[dv, "date"] <= d0).any() and (sl.loc[dv, "date"] == d0).any()  # строка ДВ на дате d входит в проверку
    u = G.utechka_real()
    assert u["cepochka"] == 0.0 and u["sloi"] == 0.0
    monkeypatch.setattr(S, "chislo_izvestnyh", lambda tp, d: np.searchsorted(tp, np.asarray(d) + np.timedelta64(30, "D"), side="right"))
    assert G.utechka_sloi(base, G.TOCHKI_UTECHKI) > 1e-6  # мутация (а) видна на настоящих рядах (слои ДВ, В3, Ку)


@lru_cache(maxsize=None)
def real_base():
    df, cols = G.K3.dannye(1, pd.read_parquet(G.PANEL_R / "PANEL_R_full_h1.parquet"), None, "full")
    return df[["ticker", "date", "tp", "rv", "vyh_d", "vyh_tp", "div_s_gap_tp", "div_s_g2", *PP.BAZA]]


def test_podmena_trogaet_tolko_budushchee_i_plohie_vhody():
    df, cols, cal, _ = sint_g()
    with pytest.raises(ValueError):
        G.schitat_h(1, df.iloc[:0], cols)
    d2 = df.copy()
    d2.loc[5, "rv"] = 0.0
    with pytest.raises(ValueError):
        G.schitat_h(1, d2, cols)
    d3 = df.copy()
    d3.loc[7, "vyh_d"] = 2.0
    with pytest.raises(ValueError):
        G.schitat_h(1, d3, cols)


# ---- правило принятия ------------------------------------------------------------------------------------------------------------------------
def rez_sint(dl_full, dl_t, delta_k=0.1):
    """REZ с Г5п = 0,3 и слоями ДВ, В3, Ку на заданное смещение (по горизонтам); контроль Ку — Г5п + delta_k (больше — контроль хуже базы)."""
    rows = []
    for h in (1, 5, 22):
        for per, dl in (("full", dl_full), ("T2019", dl_t)):
            rows.append(dict(h=h, period=per, pravilo="G5p", m17=0.3))
            rows += [dict(h=h, period=per, pravilo=v, m17=0.3 + dl[L][h]) for L, v in (("DV", "G6_DV"), ("V3", "G6_V3"), ("KU", "G6_KU"))]
            rows.append(dict(h=h, period=per, pravilo="G5p_KU_k", m17=0.3 + delta_k))
    return pd.DataFrame(rows)


def izm_vse(v=True):
    return {(L, h): v for L in T.SLOI for h in (1, 5, 22)}


def test_prinyatie_sloev_po_pravilu_kartochki():
    nizhe = {L: {1: -0.01, 5: -0.01, 22: -0.01} for L in T.SLOI}
    ravno = {L: {1: 0.0, 5: 0.0, 22: 0.0} for L in T.SLOI}
    pr = T.prinyatie(rez_sint(nizhe, ravno), izm_vse())
    assert all(pr[L]["prinyat"] for L in T.SLOI) and T.imya_g6p(pr) == "G6"  # full ниже на трёх, т2019 не выше (равно), контроль без выигрыша
    vyshe_t = {L: {1: 0.0, 5: 1e-6, 22: 0.0} for L in T.SLOI}
    assert not any(v["prinyat"] for v in T.prinyatie(rez_sint(nizhe, vyshe_t), izm_vse()).values())  # т2019 выше на одном горизонте
    odin_raven = {**nizhe, "V3": {1: -0.01, 5: 0.0, 22: -0.01}}
    pr = T.prinyatie(rez_sint(odin_raven, ravno), izm_vse())
    assert not pr["V3"]["prinyat"] and pr["DV"]["prinyat"] and pr["KU"]["prinyat"] and T.imya_g6p(pr) == "G6_DV_KU"  # «ниже» строго: равенство на непустом горизонте не годится
    pr = T.prinyatie(rez_sint(nizhe, ravno, delta_k=-0.01), izm_vse())  # контроль даёт выигрыш (ниже базы) — Ку не принят
    assert pr["DV"]["prinyat"] and pr["V3"]["prinyat"] and not pr["KU"]["prinyat"] and not pr["KU"]["kontrol_bez_vyigrysha"] and T.imya_g6p(pr) == "G6_DV_V3"
    assert T.imya_g6p(T.prinyatie(rez_sint(ravno, ravno), izm_vse())) == "G5p"  # ничего не принято — основным остаётся Г5п


def test_prinyatie_pustoj_sloj_na_gorizonte_ne_meshaet_a_pustoj_vezde_ne_prinyat():
    ravno_h22 = {L: {1: -0.01, 5: -0.01, 22: 0.0} for L in T.SLOI}
    izm = {**izm_vse(), ("DV", 22): False}
    pr = T.prinyatie(rez_sint(ravno_h22, {L: {1: 0.0, 5: 0.0, 22: 0.0} for L in T.SLOI}), izm)
    assert pr["DV"]["prinyat"] and pr["DV"]["ne_pust_na"] == [1, 5] and not pr["V3"]["prinyat"]  # ДВ пуст на h22 — равенство там допустимо; В3 не пуст и равен — не принят
    assert not T.prinyatie(rez_sint(ravno_h22, ravno_h22), izm_vse(False))["DV"]["prinyat"]  # пуст везде — не принят


def test_imya_g6p_vse_vosem_podmnozhestv():
    for nm, (dv, v3, ku) in T.SOSTAVY.items():
        pr = {L: dict(prinyat=bool(x)) for L, x in zip(("DV", "V3", "KU"), (dv, v3, ku))}
        assert T.imya_g6p(pr) == nm


# ---- настоящие ряды ---------------------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def zad(h, per):
    return G.zadacha(("p", h, per))


@lru_cache(maxsize=None)
def komp(h):
    return K1.komponenty(h, pd.read_parquet(G.PANEL_R / f"PANEL_R_full_h{h}.parquet"), pd.read_parquet(G.PANEL_R / f"PANEL_R_T2019_h{h}.parquet"))


def test_g5p_vosproizvoditsya_k_ryadam_i_rez_kruga_5_do_1e9():
    for per, god in (("full", None), ("T2019", 2019)):
        P = zad(1, per)["P"]
        Q = P if god is None else P[P["date"].dt.year == god]
        old = pd.read_parquet(G.K5_D / f"G5p_{per}_h1.parquet")
        assert (old["ticker"].to_numpy() == Q["ticker"].to_numpy()).all() and (old["date"].to_numpy() == Q["date"].to_numpy()).all()
        assert np.abs(Q["f_G5p"].to_numpy() / old["f"].to_numpy() - 1).max() < 1e-9
    k5 = pd.read_csv(G5.OUT_T / "REZ.csv")
    k5 = k5[(k5["pravilo"] == "G5_E") & (k5["h"] == 1)].set_index("period")["m17"]
    rez = pd.DataFrame(T.rez(1, zad(1, "full")["P"], zad(1, "T2019")["P"], komp(1), ("G5p",))).set_index("period")["m17"]
    assert np.abs(rez.sort_index() - k5.sort_index()).max() < 1e-9
    assert rez["full"] == pytest.approx(0.2927, abs=5e-5) and rez["T2019"] == pytest.approx(0.2256, abs=5e-5)


def test_realnye_svojstva_slojev_h1_dv_odna_stroka_t2019_sloi_pusty():
    P = zad(1, "full")["P"]
    ex = (P["vyh_d"] == 1) | (P["vyh_tp"] == 1)
    dv = P["v_dv"] == 1
    assert dv.sum() == 1 and (P.loc[dv, "ticker"] == "MTSS").all() and (P.loc[dv, "date"] == pd.Timestamp("2025-07-05")).all()  # одна строка ДВ: MTSS, суббота 05.07.2025, цель 07.07.2025
    assert ((P["div_s_gap_tp"] == 1) & (P["vyh_tp"] == 1)).sum() == 0  # строго «цель — сессия выходного дня» на панели — ни одной строки
    assert (P.loc[~ex, "f_G6_DV"] == P.loc[~ex, "f_G5p"]).all() and (P.loc[~ex, "f_G6_V3"] == P.loc[~ex, "f_G5p"]).all()  # вне ячеек выходных слои не меняют ничего
    assert (P.loc[P["date"] < pd.Timestamp("2025-03-01"), "f_G6_DV"] == P.loc[P["date"] < pd.Timestamp("2025-03-01"), "f_G5p"]).all()  # до первой сессии выходного дня — совпадает побитово
    r = P[dv].iloc[0]
    assert r["f_G6_DV"] < r["f_G5p"] and metr.qlike(r["f_G6_DV"], r["rv"]) < metr.qlike(r["f_G5p"], r["rv"])  # на строке ДВ прогноз ниже (g² не умножается), потеря меньше
    assert (P.loc[ex, "f_G6_KU"] == P.loc[ex, "f_G5p"]).all() and (P.loc[~ex, "ku_g"] > 0).mean() > 0.9
    assert set(P["ku_g"].unique()) <= {0, 1, 2, 3, 4, 5} and (P.loc[P["tp"].dt.dayofweek == 5, "ku_g"] == 0).all()
    Pt = zad(1, "T2019")["P"]
    assert (Pt["f_G6_DV"] == Pt["f_G5p"]).all() and (Pt["f_G6_V3"] == Pt["f_G5p"]).all() and (Pt["f_G6_DV_V3"] == Pt["f_G5p"]).all()  # на тесте 2019 слои ДВ и В3 пусты
    assert (Pt["f_G6_KU"] != Pt["f_G5p"]).any()  # Ку на тесте 2019 не пуст


def test_realnye_h5_dv_chetyre_stroki_i_h22_pust():
    P = zad(5, "full")["P"]
    assert (P["v_dv"] == 1).sum() == 4 and ((P["div_s_gap_tp"] == 1) & (P["vyh_tp"] == 1)).sum() == 0 and (P.loc[P["v_dv"] == 1, "date"] >= pd.Timestamp("2025-03-01")).all()
    P22 = zad(22, "full")["P"]
    assert (P22["div_s_gap_tp"] == 1).sum() == 0 and (P22["f_G6_DV"] == P22["f_G5p"]).all()  # на h22 гэпа в день цели нет — слой пуст


# ---- таблицы ---------------------------------------------------------------------------------------------------------------------------------
def test_tablicy_sloi_rez_kontrol_znach_gep_na_nastoyashchih_ryadah_h1():
    Pf, Pt = zad(1, "full")["P"].copy(), zad(1, "T2019")["P"].copy()
    izm = T.izmenil(Pf)
    assert izm == {"DV": True, "V3": True, "KU": True}
    rez = pd.DataFrame(T.rez(1, Pf, Pt, komp(1)))
    assert len(rez) == len(T.VARIANTY) * 3 and set(rez["pravilo"]) == set(T.VARIANTY)
    x = rez[(rez["pravilo"] == "G6") & (rez["period"] == "full")].iloc[0]
    assert x["m17"] == pytest.approx(metr.m17(Pf, "f_G6", (2017, 2025))) and x["ot_g5p"] == pytest.approx(x["m17"] - x["m17_g5p"]) and x["cel"] == 0.292
    pr = {L: dict(prinyat=(L == "DV")) for L in T.SLOI}
    s = pd.DataFrame(T.sloi(1, Pf, Pt, komp(1), pr, {(L, 1): v for L, v in izm.items()}))
    assert len(s) == 3 * 7 and set(s["razdel"]) == {"lestnitsa", "otdelno"}
    lf = s[(s["period"] == "full") & (s["razdel"] == "lestnitsa")].set_index("sloj")
    assert lf["prirashchenie"].iloc[1:].sum() == pytest.approx(lf.loc["+KU", "m17"] - lf.loc["G5p", "m17"])  # приращения лестницы складываются в разность Г6 и Г5п
    ot = s[(s["period"] == "full") & (s["razdel"] == "otdelno")].set_index("sloj")
    assert ot.loc["ДВ", "prinyat"] == "принят" and ot.loc["Ку", "prinyat"] == "не принят" and ot.loc["ДВ", "prirashchenie"] == pytest.approx(ot.loc["ДВ", "m17"] - lf.loc["G5p", "m17"])
    k = pd.DataFrame(T.kontrol_ku(1, Pf, Pt))
    assert len(k) == 6 and set(k["sloj"]) == {"KU_na_G5p", "KU_v_G6"} and (k["zerno"] == 20261208).all()
    r = k[(k["period"] == "full") & (k["sloj"] == "KU_na_G5p")].iloc[0]
    assert r["vyigrysh_ku"] == pytest.approx(r["m17_baza"] - r["m17_ku"]) and r["vyigrysh_ischez"] == bool(r["vyigrysh_kontrol"] <= 0)
    Pf["f_G6p"], Pt["f_G6p"] = Pf["f_G6_DV"], Pt["f_G6_DV"]
    z = pd.DataFrame(T.znach(1, Pf, Pt))
    assert set(z["pravilo"]) == {"G6", "G6p", "G5p"} and len(z) == 9 and (z["p2"].between(0, 1)).all()
    g = T.gep(1, Pf, Pt)
    sc = g[(g["razdel"] == "schet") & (g["period"] == "full")].iloc[0]
    assert sc["n_gap_dv"] == 1 and sc["n_gap_cel_vyhodnaya"] == 0 and sc["n_gap_data_vyhodnaya_cel_budni"] == 1 and sc["poterya_dv_posle"] < sc["poterya_dv_do"] and sc["razn_m17"] < 0
    assert (g[(g["razdel"] == "schet") & (g["period"] == "T2019")]["n_gap_dv"] == 0).all() and (g["razdel"] == "stroka").sum() == 1
    m = T.mnozhiteli(1, Pf)
    assert set(m["razdel"]) == {"v3", "ku"} and (m["n_strok"] > 0).all() and m["mnozhitel_sred"].gt(0).all()
    v = T.vklad(1, Pf)
    assert set(v["ryad"]) == {"G5p", "G6_DV", "G6_V3", "G6_KU", "G6"} and (v.loc[v["ryad"] == "G5p", "razn_k_G5p"] == 0).all()


def test_popytki_otkrytiya_i_ryady():
    rows = [dict(h=h, period=p, pravilo=v, m17=0.3 + 0.01 * i) for h in (1, 5, 22) for p in ("full", "full_bez2022", "T2019") for i, v in enumerate(T.VARIANTY + ("G6p",))]
    pop = T.popytki(pd.DataFrame(rows))
    assert (pop["kartochka"] == "K09").all() and (pop["krug"] == 6).all() and not {"G5p", "G6p"} & set(pop["pravilo"])
    assert (pop.loc[pop["pravilo"].isin(T.KONTROLI), "pometka"].str.endswith("контроль Ку")).all() and (pop.loc[pop["pravilo"] == "G6", "pometka"] == T.POMETKA).all()
    o = T.otkrytiya(pop, SV.REG)
    assert o["vid"].eq("основное").sum() == 6 and o.loc[o["pravilo"].isin(T.KONTROLI), "vid"].eq("контроль").all()
    assert set(o["period"]) <= {"full", "T2019"} and (np.diff(o["nakop_chisla_full"]) >= 0).all() and (o["pometka"] != "").all()
    P = zad(1, "full")["P"]
    ry = T.ryady({"full": {h: dict(P=P.assign(f_G6p=P["f_G6_DV"])) for h in (1, 5, 22)}, "T2019": {h: dict(P=P.assign(f_G6p=P["f_G6_DV"])) for h in (1, 5, 22)}}, "G6_DV")
    assert len(ry) == 12 and list(ry["G6_full_h1"].columns) == ["ticker", "date", "tp", "f", "rv", "loss"]
    np.testing.assert_allclose(ry["G6_full_h1"]["loss"], metr.qlike(ry["G6_full_h1"]["f"], ry["G6_full_h1"]["rv"]))
    assert (ry["G6_T2019_h1"]["date"].dt.year == 2019).all() and (ry["G6p_full_h1"]["f"].to_numpy() == P["f_G6_DV"].to_numpy()).all()


# ---- свод реестров: лист k6 -------------------------------------------------------------------------------------------------------------------
def test_svod_list_k6_dobavlyaetsya_posle_k5_i_povtor_nichego_ne_dublirue(tmp_path):
    assert SV.LISTY_VSE[-1] == ("k5", "krug_5", "K08") and SV.LISTY_ITOG[-1] == ("k6", "krug_6", "K09") and SV.LISTY_ITOG[:-1] == SV.LISTY_VSE
    pop = pd.DataFrame(dict(nomer=[1, 2], krug=1, kartochka="K01", pravilo=["A1", "A2"], gorizont=1, period=["full", "full"], m17=[0.4, 0.37], pometka="x"))
    otk = pd.DataFrame(dict(nomer=[1, 2], krug=1, pravilo=["A1", "A2"], vid="правило", period="full", gorizont=1, nakop_pary_full=[1, 2], nakop_pary_T2019=0, nakop_chisla_full=[1, 2], nakop_chisla_T2019=0))
    pop.to_csv(tmp_path / "POPYTKI.csv", index=False)
    otk.to_csv(tmp_path / "OTKRYTIYA.csv", index=False)
    d = tmp_path / "krug_6"
    d.mkdir()
    sp = pd.DataFrame(dict(nomer=[1, 2, 3], krug=6, kartochka="K09", pravilo=["G6", "G6", "G6_DV"], gorizont=[1, 5, 5], period=["full", "full", "T2019"], m17=[0.29, 0.56, 0.34], pometka="p"))
    so = pd.DataFrame(dict(nomer=[1, 2, 3], krug=6, pravilo=sp["pravilo"], vid="основное", period=sp["period"], gorizont=sp["gorizont"], nakop_pary_full=9, nakop_pary_T2019=9, nakop_chisla_full=9, nakop_chisla_T2019=9))
    sp.to_csv(d / "POPYTKI_k6.csv", index=False)
    so.to_csv(d / "OTKRYTIYA_k6.csv", index=False)
    k6 = SV.LISTY_ITOG[-1:]
    assert SV.svod(tmp_path, k6) == {"k6": "нет файлов"}
    (d / "OTCHET.md").write_text("x", encoding="utf-8")
    assert SV.svod(tmp_path, k6) == {"k6": "добавлен"}
    snimok = ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes())
    assert SV.svod(tmp_path, k6) == {"k6": "уже есть"}
    assert ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes()) == snimok  # повтор ничего не дублирует
    p, o2 = pd.read_csv(tmp_path / "POPYTKI.csv"), pd.read_csv(tmp_path / "OTKRYTIYA.csv")
    assert p["nomer"].tolist() == list(range(1, 6)) and o2["nomer"].tolist() == list(range(1, 6)) and p["kartochka"].tolist()[2:] == ["K09"] * 3
    assert o2[["nakop_pary_full", "nakop_pary_T2019", "nakop_chisla_full", "nakop_chisla_T2019"]].iloc[-1].tolist() == [3, 1, 4, 1]  # (G6, full) и (G6_DV, T2019) — новые пары
