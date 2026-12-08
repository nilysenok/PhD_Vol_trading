"""Круг 5 (Z08, К08): цепочка Г5 = К(В2(У(Э+(Д(пул))))) — состав вариантов на синтетике, «прогноз на d не меняется при подмене будущего» (синтетика и настоящие ряды, две даты), мутации (а)–(д)
на уровне цепочки; правило принятия слоёв, Г3В2 против круга 4, чувствительность D1, таблицы, реестры, свод листа k5."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug1 as K1, krug5_g5 as G, krug5_tabl as T, metr, pravila_k as KK, pravila_p as PP, pravila_p3 as P3, pravila_v as V, pravila_v2 as V2, smes as S, svod_reestrov as SV

PRAZDNIKI = pd.to_datetime(["2019-01-01", "2019-01-02", "2019-01-03", "2019-01-04", "2019-01-07", "2019-01-08", "2019-05-01", "2019-05-02", "2019-05-03", "2019-06-12", "2019-11-04"])


def sint_df(nt=5, seed=0):
    """nt бумаг × торговые даты ноябрь 2018 — декабрь 2019 (с праздниками); десять рядов пула h1, гэпы Д, строки выходных сессий (vyh_*)."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2018-11-01", "2019-12-31").difference(PRAZDNIKI)
    cols, n = PP.sostav(1), len(cal) - 1
    lvl = np.exp(np.cumsum(rng.normal(0, 0.05, n)))
    rows = []
    for i in range(nt):
        for j in range(n):
            gap = float(j % 40 == 7)
            tru = 1e-4 * lvl[j] * (1.0 + 0.3 * (cal[j + 1].dayofweek == 0)) * np.exp(rng.normal(0, 0.3))
            r = dict(ticker=f"T{i:02d}", date=cal[j], tp=cal[j + 1], rv=tru, div_s_gap_tp=gap, div_s_g2=3e-5 * gap, vyh_d=float(j % 25 in (3, 10)), vyh_tp=float(j % 25 in (2, 10)))
            r |= {c: 1e-4 * lvl[j] * np.exp(rng.normal(0, 0.2)) for c in cols}
            rows.append(r)
    return pd.DataFrame(rows).sort_values(["ticker", "date"]).reset_index(drop=True), cols, cal


@lru_cache(maxsize=None)
def sint_g():
    df, cols, cal = sint_df()
    return df, cols, cal, G.schitat_h(1, df, cols)


def dd_args(df):
    return (pd.Categorical(df["ticker"]).codes, df["date"].to_numpy("datetime64[ns]"), df["tp"].to_numpy("datetime64[ns]"), df["rv"].to_numpy(float))


# ---- состав цепочки ---------------------------------------------------------------------------------------------------------------------------
def test_eplus_geometricheskoe_srednee_desyati_prognozov():
    df, cols, cal, r = sint_g()
    p = G.pravila(G.dd_df(df, cols), cols)
    np.testing.assert_allclose(np.log(p["Eplus"]), (8 * np.log(p["E"]) + np.log(p["P3"]) + np.log(p["P2s"])) / 10, rtol=1e-12)
    assert p["P3"].min() > 0 and p["P2s"].min() > 0
    np.testing.assert_allclose(r["F"]["Eplus"], p["Eplus"], rtol=1e-12)
    assert (np.abs(np.log(p["Eplus"] / p["E"])) > 1e-6).any()  # P3 и P2с меняют ансамбль


def test_cepochka_poryadok_sloev_i_sostav_variantov():
    df, cols, cal, r = sint_g()
    F, a = r["F"], dd_args(df)
    yach, ex = V.nomer_yacheyki(df["vyh_d"], df["vyh_tp"]), (df["vyh_d"] == 1).to_numpy() | (df["vyh_tp"] == 1).to_numpy()
    kal = KK.kalendar_dat(a[1], a[2])
    E, Ep = F["E"], F["Eplus"]
    v2 = lambda f: f * V2.mnozhiteli_bumag(*a, f, yach)[0]  # noqa: E731
    u = lambda f: f * G.U.mnozhitel_u(*a, f)[0]  # noqa: E731
    k = lambda f: KK.sloj_k(*a, f, ex, kal)["F"]  # noqa: E731
    ozhid = {"G3_V2": v2(E), "G5_E": v2(Ep), "G5_U": v2(u(E)), "G5_K": k(v2(E)), "G5_EU": v2(u(Ep)), "G5_EK": k(v2(Ep)), "G5_UK": k(v2(u(E))), "G5": k(v2(u(Ep)))}
    assert set(ozhid) == set(T.SOSTAVY)
    for nm, f in ozhid.items():
        np.testing.assert_allclose(F[nm], f, rtol=1e-12, err_msg=nm)
    assert (np.abs(F["G5_k2"] / F["G5"] - 1) > 1e-9).any() and (np.abs(F["G3_V2_k2"] / F["G5_K"] - 1) > 1e-9).any()  # контроль: другие признаки — другой прогноз
    yv = yach == 0
    assert (F["G3_V2"][yv] == E[yv]).all()  # ячейка (0,0) слоя В2 не меняется
    assert (F["G5"][ex] == F["G5_EU"][ex]).all() and (F["G5_K"][ex] == F["G3_V2"][ex]).all()  # выходные сессии: слой К не меняет
    assert (np.abs(F["G5_V2k"] / F["G5"] - 1) > 1e-9).any()  # вариант порядка — другое число


def test_vse_varianty_polozhitelny_i_konechny_i_ekstra_g5():
    df, cols, cal, r = sint_g()
    for k, v in r["F"].items():
        assert np.isfinite(v).all() and (v > 0).all(), k
    e = r["ekstra"]
    assert {"u_m", "u_n", "k_m1", "k_m2", "k_n1", "k_n2", "k_g_dow", "k_g_sob"} <= set(e) and (e["u_m"][:1] == 1.0).all()


def test_mutacii_na_urovne_cepochki_menyayut_prognoz(monkeypatch):
    df, cols, cal, r = sint_g()
    for nm, mut in (("v", lambda mp: mp.setattr(KK, "data_priznaka", lambda date, tp: date)), ("g", lambda mp: mp.setattr(KK, "f_dlya_vtorogo", lambda f, m1: np.asarray(f, float))),
                    ("d", lambda mp: mp.setattr(KK, "tretij_chetverg", lambda dt: np.asarray(pd.DatetimeIndex(np.asarray(dt, "datetime64[ns]")).dayofweek == 4))),
                    ("b", lambda mp: mp.setattr(P3, "minimum_p3", lambda X, rv, om: PP.minimum_simpleksa_k(X, rv, om, False)))):
        with monkeypatch.context() as mp:
            mut(mp)
            r2 = G.schitat_h(1, df, cols)
        assert np.abs(r2["F"]["G5"] / r["F"]["G5"] - 1).max() > 1e-6, nm


# ---- утечка -----------------------------------------------------------------------------------------------------------------------------------
def test_utechka_sintetika_net_i_mutaciya_a_vidna(monkeypatch):
    df, cols, cal, _ = sint_g()
    daty = [cal[150], cal[230]]
    assert G.utechka(df, cols, daty) == 0.0  # прогноз на d не меняется при подмене всех rv с tp > d и признаков, рядов пула с date > d
    with monkeypatch.context() as mp:  # (а) в оценку входят строки с tp до d + 30 дней
        mp.setattr(S, "chislo_izvestnyh", lambda tp, d: np.searchsorted(tp, np.asarray(d) + np.timedelta64(30, "D"), side="right"))
        assert G.utechka(df, cols, daty) > 1e-9


def test_podmena_trogaet_tolko_budushchee():
    df, cols, cal, _ = sint_g()
    d = np.datetime64(cal[200])
    d2 = G.podmena(df, cols, d)
    pr = df["date"].to_numpy("datetime64[ns]") <= d
    assert (d2.loc[pr, list(cols) + ["vyh_d", "div_s_g2"]].to_numpy() == df.loc[pr, list(cols) + ["vyh_d", "div_s_g2"]].to_numpy()).all()
    zn = df["tp"].to_numpy("datetime64[ns]") <= d
    assert (d2["rv"].to_numpy()[zn] == df["rv"].to_numpy()[zn]).all() and (d2["rv"].to_numpy()[~zn] != df["rv"].to_numpy()[~zn]).all()


def test_plohie_vhody_pustaya_lenta_nol_rv_i_vyhodnye_ne_01():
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
def rez_sint(delta_full, delta_t, delta_k2=0.1):
    """REZ с Г3В2 = 0,3 и слоями Э+, У, К на заданное смещение (по горизонтам); контроль к2 — Г3В2 + delta_k2 (больше — контроль хуже базы)."""
    rows = []
    for h in (1, 5, 22):
        for per, dl in (("full", delta_full), ("T2019", delta_t)):
            base = 0.3
            rows.append(dict(h=h, period=per, pravilo="G3_V2", m17=base))
            for L, v in (("E", "G5_E"), ("U", "G5_U"), ("K", "G5_K")):
                rows.append(dict(h=h, period=per, pravilo=v, m17=base + dl[L][h]))
            rows.append(dict(h=h, period=per, pravilo="G3_V2_k2", m17=base + delta_k2))
    return pd.DataFrame(rows)


def test_prinyatie_slov_po_pravilu_kartochki():
    nizhe = {L: {1: -0.01, 5: -0.01, 22: -0.01} for L in "EUK"}
    ravno = {L: {1: 0.0, 5: 0.0, 22: 0.0} for L in "EUK"}
    pr = T.prinyatie(rez_sint(nizhe, ravno))
    assert all(pr[L]["prinyat"] for L in "EUK")  # full ниже на трёх, т2019 не выше (равно)
    assert T.imya_g5p(pr) == "G5"
    vyshe_t = {L: {1: 0.0, 5: 1e-6, 22: 0.0} for L in "EUK"}
    assert not any(v["prinyat"] for v in T.prinyatie(rez_sint(nizhe, vyshe_t)).values())  # т2019 выше на одном горизонте
    odin_raven = {**nizhe, "E": {1: -0.01, 5: 0.0, 22: -0.01}}
    pr = T.prinyatie(rez_sint(odin_raven, ravno))
    assert not pr["E"]["prinyat"] and pr["U"]["prinyat"] and pr["K"]["prinyat"] and T.imya_g5p(pr) == "G5_UK"  # «ниже» строго: равенство на full не годится
    pr = T.prinyatie(rez_sint(nizhe, ravno, delta_k2=-0.01))  # контроль даёт выигрыш (ниже базы) — К не принят
    assert pr["E"]["prinyat"] and pr["U"]["prinyat"] and not pr["K"]["prinyat"] and not pr["K"]["kontrol_bez_vyigrysha"] and T.imya_g5p(pr) == "G5_EU"
    assert T.imya_g5p(T.prinyatie(rez_sint(ravno, ravno))) == "G3_V2"  # ничего не принято — основным остаётся Г3В2


def test_imya_g5p_vse_vosem_podmnozhestv():
    for nm, (e, u, k) in T.SOSTAVY.items():
        pr = {L: dict(prinyat=bool(x)) for L, x in zip("EUK", (e, u, k))}
        assert T.imya_g5p(pr) == nm


# ---- D1: задержка известности -----------------------------------------------------------------------------------------------------------------
def test_otlozhit_izvestnyj_otvet_i_konec_kalendarya():
    kal = pd.to_datetime(["2020-06-15", "2020-06-16", "2020-06-17", "2020-06-18", "2020-06-19", "2020-06-22"]).to_numpy("datetime64[ns]")
    izv = pd.Series(pd.to_datetime(["2020-06-15", "2020-06-20", "2020-06-17", "2020-06-22"]), index=[10, 11, 12, 13])
    assert G.otlozhit(izv, kal, 0).tolist() == pd.to_datetime(["2020-06-15", "2020-06-22", "2020-06-17", "2020-06-22"]).tolist()  # суббота → первая торговая дата после неё
    assert G.otlozhit(izv, kal, 2).dt.strftime("%Y-%m-%d").tolist() == ["2020-06-17", "2100-01-01", "2020-06-19", "2100-01-01"]  # +2 торговых дня; за концом календаря — не известно
    assert (G.otlozhit(izv, kal, 3) >= G.otlozhit(izv, kal, 1)).all()


# ---- настоящие ряды ---------------------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def zad(h, per):
    return G.zadacha(("p", h, per))


@lru_cache(maxsize=None)
def komp(h):
    return K1.komponenty(h, pd.read_parquet(G.PANEL_R / f"PANEL_R_full_h{h}.parquet"), pd.read_parquet(G.PANEL_R / f"PANEL_R_T2019_h{h}.parquet"))


def test_g3v2_vosproizvoditsya_k_rez_kruga_4_do_1e9_i_znacheniya():
    Pf, Pt = zad(1, "full")["P"], zad(1, "T2019")["P"]
    rez = pd.DataFrame(T.rez(1, Pf, Pt, komp(1), ("G3_V2",)))
    G3 = {(1, "full"): 0.2930, (1, "T2019"): 0.2262}
    rez4 = pd.read_csv(G.K4_REZ)
    rez4 = rez4[(rez4["pravilo"] == "G3_V2") & (rez4["h"] == 1)].set_index("period")["m17"]
    mine = rez.set_index("period")["m17"]
    assert set(mine.index) == set(rez4.index) and len(mine) == 3
    assert np.abs(mine.sort_index() - rez4.sort_index()).max() < 1e-9
    for k, v in G3.items():
        assert mine[k[1]] == pytest.approx(v, abs=5e-5)


def test_realnye_svojstva_sloev_h1_vyhodnye_ne_menyayutsya_k_i_ostanovka_2022():
    P = zad(1, "full")["P"]
    ex = (P["vyh_d"] == 1) | (P["vyh_tp"] == 1)
    assert ex.sum() > 100 and (P.loc[ex, "f_G5"] == P.loc[ex, "f_G5_EU"]).all() and (P.loc[ex, "k_g_dow"] == 0).all() and (P.loc[ex, "k_g_sob"] == 0).all()
    assert (P.loc[P["tp"] == pd.Timestamp("2022-03-24"), "k_g_sob"] == 0).all()  # первая сессия после остановки торгов — не событие
    assert (P.loc[P["tp"] == pd.Timestamp("2019-06-20"), "k_g_sob"] == 3).all()  # третий четверг июня 2019
    assert (P.loc[P["tp"] == pd.Timestamp("2018-01-09"), "k_g_sob"] == 1).all()  # первая сессия после новогодних каникул 2018
    assert set(P["k_g_dow"].unique()) <= {0, 1, 2, 3, 4, 5} and (P.loc[P["tp"].dt.dayofweek == 5, "k_g_dow"] == 0).all()  # суббота основной сессии — без множителя дня недели
    assert P["u_m"].iloc[0] == 1.0 and 0.5 < P["u_m"].min() and P["u_m"].max() < 2.0
    v = zad(1, "full")["vesa"]
    assert (v["summa"] > 0.3).all() and (v["summa"] < 3.0).all() and v["mesyac"].is_monotonic_increasing


def test_d1_bez_zaderzhki_sovpadaet_s_panelyu_i_zaderzhka_ubyvayushchaya():
    a, b = G.d1_zaderzhka(5, 0), G.d1_zaderzhka(5, 3)
    assert a["rash_gap"] == 0.0 and a["rash_g2"] == 0.0  # без задержки признаки Д воспроизводят панель
    assert a["m17"] == pytest.approx(metr.m17(zad(5, "full")["P"], "f_G3_V2", (2017, 2025)), abs=1e-12)
    assert b["n_gap_strok"] < a["n_gap_strok"] and b["m17"] > a["m17"]  # решение известно позже — гэп меньше строк, потеря выше


def test_utechka_nastoyashchie_ryady_dve_daty_i_mutaciya_a(monkeypatch):
    u = G.utechka_real()
    assert u["cepochka"] == 0.0 and u["sloi"] == 0.0
    full = pd.read_parquet(G.PANEL_R / "PANEL_R_full_h1.parquet")
    base = G.K3.dannye(1, full, None, "full")[0][["ticker", "date", "tp", "rv", "vyh_d", "vyh_tp", *PP.BAZA]]
    P = base[base["date"] <= G.TOCHKI_SLOI[0]]
    assert ((P["vyh_d"] == 1) | (P["vyh_tp"] == 1)).sum() > 100  # строки выходных сессий 2025 года в проверке есть
    monkeypatch.setattr(S, "chislo_izvestnyh", lambda tp, d: np.searchsorted(tp, np.asarray(d) + np.timedelta64(30, "D"), side="right"))
    assert G.utechka_sloi(base, G.TOCHKI_SLOI) > 1e-6  # мутация (а) видна на выходных сессиях 2025 года и в слоях У, К


# ---- таблицы ---------------------------------------------------------------------------------------------------------------------------------
def test_tablicy_sloi_rez_kontrol_i_znach_na_nastoyashchih_ryadah_h1():
    Pf, Pt = zad(1, "full")["P"].copy(), zad(1, "T2019")["P"].copy()
    rez = pd.DataFrame(T.rez(1, Pf, Pt, komp(1)))
    assert len(rez) == len(T.VARIANTY) * 3 and set(rez["pravilo"]) == set(T.VARIANTY)
    x = rez[(rez["pravilo"] == "G5") & (rez["period"] == "full")].iloc[0]
    assert x["m17"] == pytest.approx(metr.m17(Pf, "f_G5", (2017, 2025))) and x["ot_g3v2"] == pytest.approx(x["m17"] - x["m17_g3v2"]) and x["cel"] == 0.292
    pr = {L: dict(prinyat=(L == "E")) for L in "EUK"}
    s = pd.DataFrame(T.sloi(1, Pf, Pt, komp(1), pr))
    assert len(s) == 3 * 8 and set(s["razdel"]) == {"lestnitsa", "otdelno", "poryadok"}
    lf = s[(s["period"] == "full") & (s["razdel"] == "lestnitsa")].set_index("sloj")
    assert lf["prirashchenie"].iloc[1:].sum() == pytest.approx(lf.loc["+K", "m17"] - lf.loc["G3_V2", "m17"])  # приращения лестницы складываются в разность Г5 и Г3В2
    ot = s[(s["period"] == "full") & (s["razdel"] == "otdelno")].set_index("sloj")
    assert ot.loc["Э+", "prinyat"] == "принят" and ot.loc["К", "prinyat"] == "не принят"
    assert ot.loc["У", "prirashchenie"] == pytest.approx(ot.loc["У", "m17"] - lf.loc["G3_V2", "m17"])
    Pf["f_G5p"], Pt["f_G5p"] = Pf["f_G5_E"], Pt["f_G5_E"]
    k = pd.DataFrame(T.kontrol_k2(1, Pf, Pt))
    assert len(k) == 6 and set(k["sloj"]) == {"K_na_G3V2", "K_v_G5"} and (k["sdvig_torg_dnej"] == 3).all()
    r = k[(k["period"] == "full") & (k["sloj"] == "K_na_G3V2")].iloc[0]
    assert r["vyigrysh_k"] == pytest.approx(r["m17_baza"] - r["m17_k"]) and r["vyigrysh_ischez"] == bool(r["vyigrysh_k2"] <= 0)
    z = pd.DataFrame(T.znach(1, Pf, Pt))
    assert set(z["pravilo"]) == {"G5", "G5p", "G3_V2"} and len(z) == 9 and (z["p2"].between(0, 1)).all()
    m = T.mnozhiteli_k(1, Pf)
    assert set(m["razdel"]) == {"mnozhitel", "stroki_po_godam"} and (m["n_strok"] > 0).all() and m.loc[m["razdel"] == "mnozhitel", "mnozhitel_sred"].gt(0).all()


def test_popytki_otkrytiya_i_ryady():
    rows = [dict(h=h, period=p, pravilo=v, m17=0.3 + 0.01 * i) for h in (1, 5, 22) for p in ("full", "full_bez2022", "T2019") for i, v in enumerate(T.VARIANTY + ("G5p",))]
    d1 = pd.DataFrame([dict(h=h, zaderzhka=s, m17=0.3 + 0.001 * s) for h in (1, 5) for s in range(4)])
    pop = T.popytki(pd.DataFrame(rows), d1)
    assert (pop["kartochka"] == "K08").all() and (pop["krug"] == 5).all() and not {"G3_V2", "G5p"} & set(pop["pravilo"])
    assert (pop.loc[pop["pravilo"].isin(T.KONTROLI), "pometka"].str.endswith("контроль к2")).all() and (pop.loc[pop["pravilo"] == "G5", "pometka"] == T.POMETKA).all()
    dz = pop[pop["pravilo"].str.startswith("D1_zaderzhka")]
    assert len(dz) == 6 and dz["pometka"].str.startswith("справочно").all() and set(dz["period"]) == {"full"}
    o = T.otkrytiya(pop, SV.REG)
    assert o["vid"].eq("основное").sum() == 6 and o.loc[o["pravilo"].isin(T.KONTROLI), "vid"].eq("контроль").all() and o.loc[o["pravilo"].str.startswith("D1_"), "vid"].eq("справочно").all()
    assert set(o["period"]) <= {"full", "T2019"} and (np.diff(o["nakop_chisla_full"]) >= 0).all() and (o["pometka"] != "").all()
    P = zad(1, "full")["P"]
    ry = T.ryady({"full": {h: dict(P=P.assign(f_G5p=P["f_G5_E"])) for h in (1, 5, 22)}, "T2019": {h: dict(P=P.assign(f_G5p=P["f_G5_E"])) for h in (1, 5, 22)}}, "G5_E")
    assert len(ry) == 12 and list(ry["G5_full_h1"].columns) == ["ticker", "date", "tp", "f", "rv", "loss"]
    np.testing.assert_allclose(ry["G5_full_h1"]["loss"], metr.qlike(ry["G5_full_h1"]["f"], ry["G5_full_h1"]["rv"]))
    assert (ry["G5_T2019_h1"]["date"].dt.year == 2019).all() and (ry["G5p_full_h1"]["f"].to_numpy() == P["f_G5_E"].to_numpy()).all()


# ---- свод реестров: лист k5 -------------------------------------------------------------------------------------------------------------------
def test_svod_list_k5_dobavlyaetsya_posle_k4_i_povtor_nichego_ne_dublirue(tmp_path):
    assert SV.LISTY[-1] == ("k4", "krug_4", "K07") and SV.LISTY_VSE[-1] == ("k5", "krug_5", "K08") and SV.LISTY_VSE[:-1] == SV.LISTY
    pop = pd.DataFrame(dict(nomer=[1, 2], krug=1, kartochka="K01", pravilo=["A1", "A2"], gorizont=1, period=["full", "full"], m17=[0.4, 0.37], pometka="x"))
    otk = pd.DataFrame(dict(nomer=[1, 2], krug=1, pravilo=["A1", "A2"], vid="правило", period="full", gorizont=1, nakop_pary_full=[1, 2], nakop_pary_T2019=0, nakop_chisla_full=[1, 2], nakop_chisla_T2019=0))
    pop.to_csv(tmp_path / "POPYTKI.csv", index=False)
    otk.to_csv(tmp_path / "OTKRYTIYA.csv", index=False)
    d = tmp_path / "krug_5"
    d.mkdir()
    sp = pd.DataFrame(dict(nomer=[1, 2, 3], krug=5, kartochka="K08", pravilo=["G5", "G5", "G5_E"], gorizont=[1, 5, 5], period=["full", "full", "T2019"], m17=[0.29, 0.56, 0.34], pometka="p"))
    so = pd.DataFrame(dict(nomer=[1, 2, 3], krug=5, pravilo=sp["pravilo"], vid="основное", period=sp["period"], gorizont=sp["gorizont"], nakop_pary_full=9, nakop_pary_T2019=9, nakop_chisla_full=9, nakop_chisla_T2019=9))
    sp.to_csv(d / "POPYTKI_k5.csv", index=False)
    so.to_csv(d / "OTKRYTIYA_k5.csv", index=False)
    k5 = SV.LISTY_VSE[-1:]
    assert SV.svod(tmp_path, k5) == {"k5": "нет файлов"}
    (d / "OTCHET.md").write_text("x", encoding="utf-8")
    assert SV.svod(tmp_path, k5) == {"k5": "добавлен"}
    snimok = ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes())
    assert SV.svod(tmp_path, k5) == {"k5": "уже есть"}
    assert ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes()) == snimok  # повтор ничего не дублирует
    p, o2 = pd.read_csv(tmp_path / "POPYTKI.csv"), pd.read_csv(tmp_path / "OTKRYTIYA.csv")
    assert p["nomer"].tolist() == list(range(1, 6)) and o2["nomer"].tolist() == list(range(1, 6)) and p["kartochka"].tolist()[2:] == ["K08"] * 3
    assert o2[["nakop_pary_full", "nakop_pary_T2019", "nakop_chisla_full", "nakop_chisla_T2019"]].iloc[-1].tolist() == [3, 1, 4, 1]  # (G5, full) и (G5_E, T2019) — новые пары
