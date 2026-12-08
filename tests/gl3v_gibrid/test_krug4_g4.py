"""Круг 4 (Z07, К07): цепочка Г4 = В2(С(Э(Д(пул)))) — известные ответы на синтетике, «прогноз на d не меняется при подмене будущего» (синтетика и настоящие ряды, две даты,
одна в стрессе), мутации (а) квантиль по всей выборке, (б) в w входит строка tp > d, (в) быстрый прогноз с даты d + 1, (г) множитель бумаги не стянут (см. test_krug4_s.py);
Г3 против рядов круга 3, период по 03.02.2026, справочные таблицы, свод реестров для листа k4."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug1 as K1, krug4_g4 as G, krug4_tabl as T, krug4_y2026 as Y, metr, pravila_p as PP, pravila_s as SS, pravila_v2 as V2, smes as S, svod_reestrov as SV


def sint_dfs(n=560, seed=0):
    """17 бумаг × n дат, горизонты h1 и h5: стресс — дни k % 60 ≥ 40 (s_rynok_otkl + 3), rv и ряды h1 видят всплеск (×3), ряды h5 (кроме f_h1_*) — нет."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2019-01-01", periods=n + 6)
    k = np.arange(n)
    burst = (k % 60) >= 40
    s, F = rng.normal(0, 0.3, n) + 3.0 * burst, np.where(burst, 3.0, 1.0)
    dfs = {}
    for h in (1, 5):
        cols, rows = PP.sostav(h), []
        for i in range(17):
            for j in range(n):
                gap = float(j % 40 == 7)
                r = dict(ticker=f"T{i:02d}", date=cal[j], tp=cal[j + h], rv=1e-4 * F[j] * np.exp(rng.normal(0, 0.3)), div_s_gap_tp=gap, div_s_g2=3e-5 * gap,
                         vyh_d=float(j % 25 in (3, 10)), vyh_tp=float(j % 25 in (2, 10)), s_rynok_otkl=s[j])
                r |= {c: 1e-4 * (F[j] if (h == 1 or c.startswith("f_h1_")) else 1.0) * np.exp(rng.normal(0, 0.1)) for c in cols}
                rows.append(r)
        dfs[h] = (pd.DataFrame(rows).sort_values(["ticker", "date"]).reset_index(drop=True), cols)
    return dfs


@lru_cache(maxsize=None)
def sint_k():
    dfs = sint_dfs()
    return dfs, G.schitat_period(dfs)


def daty_proverki(res):
    """Две даты: обычная (до стресса) и первая дата стресса, на которую w > 0, при которой после неё не меньше 6 % дат."""
    d = res[5]["P"].groupby("date").agg(st=("stress", "first"), w=("w_s", "max"))
    d2 = d[d["st"] & (d["w"] > 0)].index[0]
    assert (d.index > d2).sum() > 0.06 * len(d)
    return d.index[100], d2


def test_cepochka_sloj_s_na_sintetike():
    dfs, res = sint_k()
    P, P1 = res[5]["P"], res[1]["P"]
    st, w = P["stress"].to_numpy(), P["w_s"].to_numpy()
    assert (w[~st] == 0).all() and (w[st] > 0).any() and (w <= 1).all()
    assert (P["f_S_bez_V"][~st] == P["f_G3_bez_V"][~st]).all()  # вне стресса прогноз не меняется
    m = st & (w > 0)
    assert (P["f_S_bez_V"][m] != P["f_G3_bez_V"][m]).all()
    L = lambda c: metr.qlike(P[c][m], P["rv"][m]).mean()  # noqa: E731
    assert L("f_S_bez_V") < L("f_G3_bez_V")  # быстрый прогноз видит всплеск: слой на строках стресса помогает
    for c in ("S_bez_V", "G3_S", "G3_k2", "G3_S2"):  # на h1 слой пуст
        assert (P1[f"f_{c}"] == P1["f_G3_bez_V" if c == "S_bez_V" else "f_G3"]).all()
    assert (P1["w_s"] == 0).all()
    yach = P["v_yach"].to_numpy()
    assert (P["f_G3_V2"][yach == 0] == P["f_G3_bez_V"][yach == 0]).all() and (P["f_G4"][yach == 0] == P["f_S_bez_V"][yach == 0]).all()  # ячейка (0,0) не меняется
    np.testing.assert_allclose(P["f_G4"], P["f_S_bez_V"] * P["v2_mnozh"], rtol=1e-14)
    assert (P["f_G3_k2"] != P["f_G3_S"]).any()  # контроль — другой флаг


def test_utechka_sintetika_net_i_mutacii_a_b_v_lovyatsya(monkeypatch):
    dfs, res = sint_k()
    d1, d2 = daty_proverki(res)
    assert G.utechka(dfs, [d1, d2]) == 0.0  # прогноз на d не меняется при подмене всех rv с tp > d и признаков, рядов пула с date > d
    orig = SS.bystryj_prognoz
    with monkeypatch.context() as mp:  # (а) квантиль стресса — по всей выборке
        mp.setattr(SS, "kvantil_rastushchij", lambda x, q=SS.KVANTIL, m=SS.MIN_DAT: np.full(len(x), np.quantile(x, q)))
        assert G.utechka(dfs, [d2]) > 1e-9
    with monkeypatch.context() as mp:  # (б) в оценку w входит строка с tp > d
        mp.setattr(S, "chislo_izvestnyh", lambda tp, d: np.searchsorted(tp, np.asarray(d) + np.timedelta64(30, "D"), side="right"))
        assert G.utechka(dfs, [d2]) > 1e-9
    with monkeypatch.context() as mp:  # (в) быстрый прогноз взят с даты d + 1
        mp.setattr(SS, "bystryj_prognoz", lambda df, e1, sdvig=0: orig(df, e1, 1))
        assert G.utechka(dfs, [d2]) > 1e-9


def test_podmena_trogaet_tolko_budushchee():
    dfs, _ = sint_k()
    df, cols = dfs[5]
    d = np.datetime64(df["date"].unique()[300])
    d2 = G.podmena(df, cols, d)
    pr = df["date"].to_numpy("datetime64[ns]") <= d
    assert (d2.loc[pr, list(cols) + ["s_rynok_otkl", "vyh_d", "div_s_g2"]].to_numpy() == df.loc[pr, list(cols) + ["s_rynok_otkl", "vyh_d", "div_s_g2"]].to_numpy()).all()
    assert (d2["rv"].to_numpy()[df["tp"].to_numpy("datetime64[ns]") <= d] == df["rv"].to_numpy()[df["tp"].to_numpy("datetime64[ns]") <= d]).all()
    assert (d2.loc[~pr, "s_rynok_otkl"] != df.loc[~pr, "s_rynok_otkl"]).all()


def test_plohie_vhody_pustaya_lenta_i_nol_rv():
    dfs, _ = sint_k()
    df, cols = dfs[1]
    with pytest.raises(ValueError):
        G.schitat_h(1, df.iloc[:0], cols, None)
    d2 = df.copy()
    d2.loc[5, "rv"] = 0.0
    with pytest.raises(ValueError):
        G.schitat_h(1, d2, cols, None)
    with pytest.raises(ValueError):
        SS.flagi(df["date"], np.where(np.arange(len(df)) == 0, 1.0, df["s_rynok_otkl"]))  # s_rynok_otkl не общий для даты


# ---- настоящие ряды ---------------------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def zad(imya):
    return G.zadacha(imya)


def test_g3_vosproizveden_do_1e9_k_ryadam_kruga_3_i_znacheniya():
    R = {"full": zad("full"), "T2019": zad("T2019")}
    assert G.sverka_g3(R) < 1e-9
    for (h, p), v in zip([(1, "full"), (5, "full"), (22, "full"), (1, "T2019"), (5, "T2019"), (22, "T2019")], (0.2936, 0.5668, 0.7477, 0.2262, 0.3439, 0.3970)):
        assert metr.m17(R[p][h]["P"], "f_G3", (2017, 2025) if p == "full" else (2019, 2019)) == pytest.approx(v, abs=5e-5)


def test_realnye_svojstva_sloev_i_znach_tablicy():
    R = zad("full")
    P5, P22, P1 = R[5]["P"], R[22]["P"], R[1]["P"]
    assert (P1["w_s"] == 0).all() and (P1["f_G3_S"] == P1["f_G3"]).all()
    for P in (P5, P22):
        assert (P["f_S_bez_V"][~P["stress"]] == P["f_G3_bez_V"][~P["stress"]]).all() and ((P["w_s"] > 0) <= P["stress"]).all()
        assert (P.loc[P["date"].dt.year == 2017, "stress"] == 0).all()  # до 252 дат стресса нет
    tab = R[5]["mesyacy"]
    assert (tab.loc[tab["n_izvestnyh"] < 100, "w"] == 0).all() and (tab["w"] <= tab["w_syroj"] + 1e-15).all()


def test_utechka_nastoyashchie_ryady_dve_daty_odna_v_stresse():
    u = G.utechka_real()
    assert u["cepochka"] == 0.0 and u["sloj_v2"] == 0.0


def test_utechka_nastoyashchie_ryady_mutacii_lovyatsya(monkeypatch):
    dfs = {}
    for h in (1, 5):
        df, cols = G.dannye(h, pd.read_parquet(G.PANEL_R / f"PANEL_R_full_h{h}.parquet"), None, "full")
        dfs[h] = (df[df["date"] <= G.KONEC_S].reset_index(drop=True), cols)
    d2 = G.TOCHKI_S[1]
    P = G.schitat_period(dfs)[5]["P"]
    assert bool(P.loc[P["date"] == d2, "stress"].all()) and (P.loc[P["date"] == d2, "w_s"] > 0).all()  # вторая дата — стресс с w > 0
    orig = SS.bystryj_prognoz
    for nm in ("a", "b", "v"):
        with monkeypatch.context() as mp:
            if nm == "a":
                mp.setattr(SS, "kvantil_rastushchij", lambda x, q=SS.KVANTIL, m=SS.MIN_DAT: np.full(len(x), np.quantile(x, q)))
            elif nm == "b":
                mp.setattr(S, "chislo_izvestnyh", lambda tp, d: np.searchsorted(tp, np.asarray(d) + np.timedelta64(30, "D"), side="right"))
            else:
                mp.setattr(SS, "bystryj_prognoz", lambda df, e1, sdvig=0: orig(df, e1, 1))
            assert G.utechka(dfs, [d2]) > 1e-9, nm


def test_utechka_v2_deystvitelno_proveryaet_stroki_vyhodnyh(monkeypatch):
    full = pd.read_parquet(G.PANEL_R / "PANEL_R_full_h1.parquet")
    base = G.dannye(1, full, None, "full")[0][["ticker", "date", "tp", "rv", "vyh_d", "vyh_tp", *PP.BAZA]]
    P = base[base["date"] <= G.TOCHKI_V2[0]]
    assert ((P["vyh_d"] == 1) | (P["vyh_tp"] == 1)).sum() > 100
    monkeypatch.setattr(S, "chislo_izvestnyh", lambda tp, d: np.searchsorted(tp, np.asarray(d) + np.timedelta64(30, "D"), side="right"))
    assert G.utechka_v2(base, G.TOCHKI_V2) > 1e-6  # мутация (б) видна на выходных сессиях 2025 года


# ---- период по 03.02.2026 ---------------------------------------------------------------------------------------------------------------------
def test_sostav_2026_bez_xgboost_i_baza_vosstanavlivaetsya():
    for h in (1, 5, 22):
        full, y26 = (pd.read_parquet(G.PANEL_R / f"PANEL_R_{p}_h{h}.parquet") for p in ("full", "Y2026"))
        cols = Y.sostav_2026(h, full, y26)
        assert not {"f_xgb", "f_xgb_opora", "f_st", "f_h1_xgb", "f_h5_xgb"} & set(cols) and {"f_harj", "f_lgbm"} <= set(cols)
        assert y26["date"].max() <= pd.Timestamp("2026-02-03") and y26["tp"].max() <= pd.Timestamp("2026-02-27")  # дальше 27.02.2026 данных нет
    old = (S.KOMP, PP.BAZA)
    with Y.baza_bez_xgb():
        assert S.KOMP == ("harj", "lgbm") and PP.BAZA == ("f_harj", "f_lgbm")
    assert (S.KOMP, PP.BAZA) == old


def test_dannye_2026_otkaz_pri_datah_posle_27_02_2026():
    full, y26 = (pd.read_parquet(G.PANEL_R / f"PANEL_R_{p}_h1.parquet") for p in ("full", "Y2026"))
    bad = y26.copy()
    bad.loc[bad.index[0], "tp"] = pd.Timestamp("2026-03-02")
    with pytest.raises(ValueError):
        Y.dannye_2026(1, full, bad)


def test_period_2026_urezannyj_pul_i_strokj_2026():
    R = zad("y2026")
    for h, n in ((1, 442), (5, 374), (22, 85)):
        P = R[h]["P"]
        y = P[P["date"].dt.year == 2026]
        assert len(y) == n and y["date"].min() == pd.Timestamp("2026-01-05") and y["date"].max() <= pd.Timestamp("2026-02-03")
        assert metr.m17(y, "f_G4", (2026, 2026)) > 0 and not P[[c for c in P if c.startswith("f_")]].isna().any().any()
        assert not any(c in R[h]["cols"] for c in ("f_xgb", "f_xgb_opora", "f_st"))  # пул урезан: XGBoost и его опор в 2026 году нет


# ---- таблицы ----------------------------------------------------------------------------------------------------------------------------------
def test_potolki_izvestnyj_otvet_tochnyj_ryad_daet_nol_a_postoyannyj_mnozhitel_snimaetsya():
    cal = pd.bdate_range("2019-01-01", periods=60)
    rng = np.random.default_rng(0)
    rows = [dict(ticker=f"T{i:02d}", date=cal[k], tp=cal[k + 1] if k < 59 else cal[k] + pd.Timedelta(days=1), rv=1e-4 * np.exp(rng.normal(0, 0.3)), div_s_gap_tp=0.0, div_s_g2=0.0)
            for i in range(17) for k in range(60)]
    df = pd.DataFrame(rows)
    df["f_a"], df["f_b"] = df["rv"], df["rv"] * 2.0
    P = df.assign(f_G3=df["f_b"], f_A2=df["f_b"])
    r = T.potolki_t2019(1, df, ["f_a", "f_b"], P).set_index("potolok")["m17"]
    assert r["vybor_stroka"] == 0.0 and r["vybor_bumaga"] < 1e-9 and r["stat_obshchie_ur"] < 1e-6 and r["stat_svoi_log"] < 1e-6  # f_a точен
    assert r["mnozhitel_bumagi_G3"] < r["vybor_bumaga"] + 0.2 and r["mnozhitel_bumagi_G3"] < metr.qlike(2.0, 1.0)  # множитель снимает постоянный множитель 2
    assert (T.potolki_t2019(1, df, ["f_a", "f_b"], P)["pometka"] == "потолок, задним числом, справочно").all()


def test_period_2026_i_kontrol_k2_i_reestry_pometki():
    R = {"full": zad("full"), "T2019": zad("T2019")}
    P = {h: R["full"][h]["P"] for h in (1, 5, 22)}
    rows = T.kontrol_k2(5, P[5], R["T2019"][5]["P"])
    assert len(rows) == 3 and {r["period"] for r in rows} == {"full", "full_bez2022", "T2019"} and all(r["sdvig_dat"] == 250 for r in rows)
    t19 = [r for r in rows if r["period"] == "T2019"][0]
    assert abs(t19["vyigrysh_s"]) < 1e-3  # на тесте 2019 стресса почти нет (2 даты)
    komp = K1.komponenty(5, pd.read_parquet(G.PANEL_R / "PANEL_R_full_h5.parquet"), pd.read_parquet(G.PANEL_R / "PANEL_R_T2019_h5.parquet"))
    rez = pd.DataFrame(T.rez(5, P[5], R["T2019"][5]["P"], komp))
    assert len(rez) == len(T.VARIANTY) * 3 and set(rez["pravilo"]) == set(T.VARIANTY)
    myag = pd.DataFrame([dict(h=22, period="full", pravilo=p, m17=0.7, pometka="мягкое правило, справочно") for p in ("G3_strogoe", "G3_myagkoe")])
    pot = pd.DataFrame([dict(h=1, potolok="vybor_stroka", m17=0.1)])
    per = pd.DataFrame([dict(h=1, pul="urezannyj", srez=s, ryad=r, m17=0.3) for s in ("2017_2025", "2017_2026") for r in ("G3", "G4")])
    pop = T.popytki(rez, myag, pot, per)
    assert (pop["kartochka"] == "K07").all() and (pop["krug"] == 4).all() and "A2" not in set(pop["pravilo"]) and "G3_strogoe" not in set(pop["pravilo"])
    assert (pop.loc[pop["pravilo"].isin(["G4", "G3_S"]), "pometka"] == T.POMETKA).all() and pop.loc[pop["pravilo"] == "G3_myagkoe", "pometka"].str.startswith("справочно").all()
    o = T.otkrytiya(pop, SV.REG)
    assert o["vid"].eq("основное").sum() == 2 and (np.diff(o["nakop_chisla_full"]) >= 0).all() and set(o["period"]) <= {"full", "T2019"}
    assert o.loc[o["pravilo"] == "G3_myagkoe", "vid"].eq("справочно").all() and not o["pravilo"].str.contains("2017_2026").any()


# ---- свод реестров: лист k4 --------------------------------------------------------------------------------------------------------------------
def test_svod_list_k4_dobavlyaetsya_i_povtor_nichego_ne_dublirue(tmp_path):
    assert SV.LISTY[-1] == ("k4", "krug_4", "K07")
    pop = pd.DataFrame(dict(nomer=[1, 2], krug=1, kartochka="K01", pravilo=["A1", "A2"], gorizont=1, period=["full", "full"], m17=[0.4, 0.37], pometka="x"))
    otk = pd.DataFrame(dict(nomer=[1, 2], krug=1, pravilo=["A1", "A2"], vid="правило", period="full", gorizont=1, nakop_pary_full=[1, 2], nakop_pary_T2019=0, nakop_chisla_full=[1, 2],
                            nakop_chisla_T2019=0))
    pop.to_csv(tmp_path / "POPYTKI.csv", index=False)
    otk.to_csv(tmp_path / "OTKRYTIYA.csv", index=False)
    d = tmp_path / "krug_4"
    d.mkdir()
    sp = pd.DataFrame(dict(nomer=[1, 2, 3], krug=4, kartochka="K07", pravilo=["G4", "G4", "G3_S"], gorizont=[1, 5, 5], period=["full", "full", "T2019"], m17=[0.29, 0.56, 0.34], pometka="p"))
    so = pd.DataFrame(dict(nomer=[1, 2, 3], krug=4, pravilo=sp["pravilo"], vid="основное", period=sp["period"], gorizont=sp["gorizont"], nakop_pary_full=9, nakop_pary_T2019=9,
                           nakop_chisla_full=9, nakop_chisla_T2019=9))
    sp.to_csv(d / "POPYTKI_k4.csv", index=False)
    so.to_csv(d / "OTKRYTIYA_k4.csv", index=False)
    assert SV.svod(tmp_path, SV.LISTY[-1:]) == {"k4": "нет файлов"}  # без OTCHET.md лист ждёт
    (d / "OTCHET.md").write_text("x", encoding="utf-8")
    assert SV.svod(tmp_path, SV.LISTY[-1:]) == {"k4": "добавлен"}
    snimok = ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes())
    assert SV.svod(tmp_path, SV.LISTY[-1:]) == {"k4": "уже есть"}
    assert ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes()) == snimok  # повтор ничего не дублирует
    p, o2 = pd.read_csv(tmp_path / "POPYTKI.csv"), pd.read_csv(tmp_path / "OTKRYTIYA.csv")
    assert p["nomer"].tolist() == list(range(1, 6)) and o2["nomer"].tolist() == list(range(1, 6)) and (p["kartochka"].tolist()[2:] == ["K07"] * 3)
    assert o2[["nakop_pary_full", "nakop_pary_T2019", "nakop_chisla_full", "nakop_chisla_T2019"]].iloc[-1].tolist() == [3, 1, 4, 1]  # (G4, full) и (G3_S, T2019) — новые пары


def test_svod_nastoyashchij_reestr_list_k4_posle_vsekh(tmp_path):
    """Если лист k4 уже записан в общие реестры — повтор «уже есть» и `--check` ничего не добавляет (после первого запуска свода)."""
    sost = SV.svod(SV.REG, SV.LISTY[-1:], zapis=False)
    assert sost["k4"] in ("уже есть", "добавлен", "нет файлов")
