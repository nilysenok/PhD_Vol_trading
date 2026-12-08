"""Круг 8 (Z12, К11): цепочка Г8 = Л(+Ар(Эа(Г7п))) — состав вариантов на синтетике, «прогноз на d не меняется при подмене будущего» (синтетика и настоящие ряды: октябрь 2021 и январь 2022), мутация (а) на уровне цепочки;
правило принятия слоёв, имя Г8п, контроль Л, таблицы Л по месяцам и окнам, шесть чисел и планки, реестры, ряды, свод листа k8."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug7_g7 as G7, krug8_g8 as G, krug8_tabl as T, metr, pravila_l as PL, smes as S, svod_reestrov as SV
from tests.gl3v_gibrid.test_krug5_g5 import sint_df

DATY = ("2019-09-13", "2019-11-15")  # Л на синтетике действует с середины 2019 года (126 известных дат)


@lru_cache(maxsize=None)
def sint8():
    df, cols, _ = sint_df()
    s = pd.Series(np.random.default_rng(8).normal(size=df["date"].nunique()), index=np.sort(df["date"].unique()))
    return df.assign(s_rynok_otkl=df["date"].map(s).to_numpy()), cols


@lru_cache(maxsize=None)
def sint8_r():
    df, cols = sint8()
    return G.schitat_h(1, df, cols)


# ---- состав вариантов ------------------------------------------------------------------------------------------------------------------------
def test_varianty_sostav_g7p_sovpadaet_s_krugom7_i_sloi_menyayut_pryognoz():
    df, cols = sint8()
    F = sint8_r()["F"]
    assert list(F) == list(T.VARIANTY) and all(np.isfinite(v).all() and (v > 0).all() for v in F.values())
    np.testing.assert_array_equal(F["G7p"], G7.schitat_h(1, df, cols, list(cols))["F"]["G7_DK_V4"])  # основа — Г7п круга 7 точно
    for k in ("G8_Ea", "G8_Ar", "G8_L", "G8_Ea_Ar", "G8_Ea_L", "G8_Ar_L", "G8", "G8_L2", "G8_L_k"):
        assert np.abs(F[k] / F["G7p"] - 1).max() > 1e-6  # каждый слой на синтетике не пуст
    assert np.abs(F["G8"] / F["G8_Ea_Ar"] - 1).max() > 1e-6 and np.abs(F["G8_L"] / F["G8_L_k"] - 1).max() > 1e-6


def test_sloj_l_ne_menyaet_pervye_126_dat_i_dejstvuet_potom():
    df, _ = sint8()
    r = sint8_r()
    F, ex = r["F"], r["ekstra"]
    rano = (df["date"] < np.sort(df["date"].unique())[126]).to_numpy()
    np.testing.assert_array_equal(F["G8_L"][rano], F["G7p"][rano])  # множитель Л = 1 пока известных дат меньше 126
    np.testing.assert_array_equal(ex["m_G8_L"][rano], 1.0)
    assert np.abs(ex["m_G8_L"][~rano] - 1).max() > 1e-3 and set(ex) >= {"m_G8_L", "m_G8", "l_s2", "l_sb2", "l_nk"}


def test_e_i_e0_poluchayut_odin_mnozhitel_l_forma_dk_sohranena():
    df, _ = sint8()
    F, ex = sint8_r()["F"], sint8_r()["ekstra"]
    bez = (df["div_s_gap_tp"] != 1).to_numpy() & (df["vyh_d"] == 0).to_numpy() & (df["vyh_tp"] == 0).to_numpy()  # вне гэпа и ячеек выходных прогноз = Э·m
    np.testing.assert_allclose(F["G8_L"][bez] / F["G7p"][bez], ex["m_G8_L"][bez], rtol=1e-12)


# ---- утечка ------------------------------------------------------------------------------------------------------------------------------------
def test_utechka_cepochki_sintetika_i_mutaciya_a(monkeypatch):
    df, cols = sint8()
    assert G.utechka(df, cols, DATY, 1) == 0.0  # прогноз всех вариантов (Эа, +Ар, Л, Л2) на d не меняется при подмене rv (tp > d), признаков, рядов пула и s (date > d)
    with monkeypatch.context() as mp:  # (а) в оценку входят строки с tp до d + 30 дней
        mp.setattr(S, "chislo_izvestnyh", lambda tp, dd: np.searchsorted(tp, np.asarray(dd) + np.timedelta64(30, "D"), side="right"))
        assert G.utechka(df, cols, DATY, 1) > 1e-9


def test_utechka_l_i_l2_na_sintetike():
    df, _ = sint8()
    x = df[["ticker", "date", "tp", "rv", "s_rynok_otkl", "vyh_d", "vyh_tp", "div_s_gap_tp", "div_s_g2", *G.PP.BAZA[:3]]]
    assert G.utechka_l(x, DATY) == 0.0


def test_utechka_real_dve_daty_odna_v_yanvare_2022():
    if not (G.PANEL_R7 / "PANEL_R7_full_h22.parquet").exists():
        pytest.skip("нет панелей panel_r7")
    assert len(G.TOCHKI_UTECHKI) == 2 and "2022-01-14" in G.TOCHKI_UTECHKI and "2022-01-14" in G.TOCHKI_SLOI and "2020-03-13" in G.TOCHKI_SLOI
    u = G.utechka_real()
    assert set(u) == {"cepochka_h1", "cepochka_h22", "l_l2", "aktiven_L"} and u["aktiven_L"] == 1.0  # на проверяемых датах множитель Л не единица
    assert u["cepochka_h1"] == 0.0 and u["cepochka_h22"] == 0.0 and u["l_l2"] == 0.0


# ---- правило принятия ------------------------------------------------------------------------------------------------------------------------
def rez_df(m17: dict, kontrol: float = 1.01) -> pd.DataFrame:
    """m17: {(вариант, h, срез): число}; Г7п = 1; слои ниже на full (0,9) и равны на T2019; контроль Л выше Г7п (1,01)."""
    rows = []
    for v in ("G7p", "G8_Ea", "G8_Ar", "G8_L", "G8_L_k"):
        for h in (1, 5, 22):
            for per, base in (("full", 1.0 if v == "G7p" else (kontrol if v == "G8_L_k" else 0.9)), ("T2019", 1.0)):
                rows.append(dict(pravilo=v, h=h, period=per, m17=m17.get((v, h, per), base)))
    return pd.DataFrame(rows)


def test_prinyatie_izvestnye_otvety():
    r = rez_df({})
    p = T.prinyatie(r, T.kontrol(r))
    assert all(p[L]["prinyat"] for L in p)  # все слои ниже на full на трёх горизонтах, не выше на т2019; контроль Л выше Г7п
    r = rez_df({}, kontrol=0.95)  # контроль тоже ниже Г7п — выигрыш Л не исчез
    p = T.prinyatie(r, T.kontrol(r))
    assert not p["L"]["prinyat"] and not p["L"]["kontrol_bez_vyigrysha"] and p["Ea"]["prinyat"] and p["Ar"]["prinyat"]  # контроль — только для Л
    r = rez_df({("G8_Ar", 22, "T2019"): 1.0 + 1e-6})
    p = T.prinyatie(r, T.kontrol(r))
    assert not p["Ar"]["prinyat"] and not p["Ar"]["t2019_ne_vyshe"] and p["Ar"]["full_nizhe"]  # выше на т2019 на одном горизонте
    r = rez_df({("G8_Ea", 22, "T2019"): 1.0 + 1e-13})
    assert T.prinyatie(r, T.kontrol(r))["Ea"]["prinyat"]  # допуск 1e-12
    r = rez_df({("G8_Ea", 5, "full"): 1.0})
    p = T.prinyatie(r, T.kontrol(r))
    assert not p["Ea"]["prinyat"] and not p["Ea"]["full_nizhe"]  # равен Г7п на full хотя бы на одном горизонте — не ниже (слоёв-«пустых» в К11 нет)
    r = rez_df({("G8_L", 1, "full"): 1.1})
    assert not T.prinyatie(r, T.kontrol(r))["L"]["prinyat"]  # хуже Г7п на одном горизонте


def test_kontrol_ischez_tolko_esli_kontrol_ne_nizhe_g7p_na_vseh_gorizontah():
    r = rez_df({("G8_L_k", 5, "full"): 0.99})
    k = T.kontrol(r)
    assert k[1]["ischez"] and not k[5]["ischez"] and k[5]["vyigrysh_kontrol"] == pytest.approx(0.01) and k[22]["vyigrysh_L"] == pytest.approx(0.1)
    assert not all(x["ischez"] for x in k.values())


def test_imya_g8p_i_izmenenie_tablicy_sloev():
    pr = lambda *s: {L: dict(prinyat=bool(x)) for L, x in zip(("Ea", "Ar", "L"), s)}  # noqa: E731
    assert [T.imya_g8p(pr(*s)) for s in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1))] == ["G7p", "G8_Ea", "G8_Ar", "G8_L", "G8_Ea_Ar", "G8_Ea_L", "G8_Ar_L", "G8"]


# ---- множитель Л по месяцам и окнам ----------------------------------------------------------------------------------------------------------
def test_mnozhitel_l_tablica_mesyacy_i_okna():
    cal = pd.bdate_range("2020-01-02", "2022-03-31")
    rng = np.random.default_rng(2)
    n = len(cal)
    m = np.where((cal >= "2020-02-01") & (cal <= "2020-03-31"), 1.4, 1.0)
    rows = pd.DataFrame(dict(date=np.repeat(cal, 2), ticker=np.tile(["A", "B"], n))).assign(rv=1.0, f_G7p=1.0)
    rows["f_G8_L"], rows["f_G8"] = 2.0, 1.0  # Л: прогноз 2 при rv 1 — хуже Г7п
    rows["m_G8_L"], rows["m_G8"], rows["l_s2"], rows["l_sb2"] = np.repeat(m, 2), np.repeat(m, 2), 0.5, 0.4
    t = T.mnozhitel_l(1, rows)
    assert (t["razdel"] == "okno").sum() == 2 and set(t.loc[t["razdel"] == "okno", "metka"]) == {"2022_yan_fev", "2020_fev_mar"}
    ok = t[t["metka"] == "2020_fev_mar"].iloc[0]
    assert ok["m_sred"] == pytest.approx(1.4) and ok["m_min"] == pytest.approx(1.4) and ok["m_max"] == pytest.approx(1.4) and ok["n_dat"] == 42  # будни 03.02–31.03.2020: 20 в феврале и 22 в марте
    o22 = t[t["metka"] == "2022_yan_fev"].iloc[0]
    assert o22["m_sred"] == pytest.approx(1.0) and o22["dQ_L"] < 0 and o22["dQ_G8"] == pytest.approx(0.0)  # Г7п − Л < 0 при худшем прогнозе; Г8 = Г7п
    assert (t["razdel"] == "mesyac").sum() == len(pd.Series(cal.strftime("%Y-%m")).unique())


# ---- шесть чисел и планки, реестры, ряды, свод ----------------------------------------------------------------------------------------------
def tmp_rez_znach(tmp_path, m17_full, m17_t19, p2, holm):
    rows, z = [], []
    cel = {("full", 1): 0.292, ("full", 5): 0.469, ("full", 22): 0.678, ("T2019", 1): 0.207, ("T2019", 5): 0.293, ("T2019", 22): 0.310}
    for imya in ("G8", "G8p", "G7p"):
        for h in (1, 5, 22):
            for per, m in (("full", m17_full[h]), ("T2019", m17_t19[h]), ("full_bez2022", 0.3)):
                c = cel.get((per, h), np.nan)
                rows.append(dict(pravilo=imya, h=h, period=per, m17=m, cel=c, ot_celi_pct=100 * (m / c - 1), ot_g7p_pct=0.0, ot_luchshej=m - 0.9 if per != "full_bez2022" else 0.0, ot_luchshej_pct=0.0))
            z.append(dict(pravilo=imya, period="full", h=h, p2=p2[h], p2_holm3=holm[h]))
    pd.DataFrame(rows).to_csv(tmp_path / "REZ.csv", index=False)
    pd.DataFrame(z).to_csv(tmp_path / "ZNACH.csv", index=False)


def test_shest_chisel_planki_izvestnyj_otvet(tmp_path):
    lo, t19 = {1: 0.29, 5: 0.46, 22: 0.67}, {1: 0.20, 5: 0.29, 22: 0.30}
    tmp_rez_znach(tmp_path, lo, t19, {h: 0.001 for h in lo}, {h: 0.003 for h in lo})
    s = T.shest_chisel(tmp_path)
    for imya in ("G8", "G8p", "G7p"):
        assert f"{imya}: планка 0 да; 1 да; 2 да (Холм 3: да); 3: 6 из 6" in s
    hi = {1: 0.31, 5: 0.61, 22: 0.71}
    tmp_rez_znach(tmp_path, hi, {h: 0.4 for h in hi}, {1: 0.02, 5: 0.001, 22: 0.001}, {1: 0.06, 5: 0.003, 22: 0.003})
    assert "G8p: планка 0 да; 1 нет; 2 нет (Холм 3: нет); 3: 0 из 6" in T.shest_chisel(tmp_path)


def test_otkrytiya_schet_i_vid_i_urez_pul(tmp_path):
    k1p = pd.DataFrame(dict(nomer=[1, 2], krug=1, kartochka="K01", pravilo=["A1", "G8"], gorizont=1, period=["full", "full"], m17=0.4, pometka="x"))
    k1o = pd.DataFrame(dict(nomer=[1, 2], krug=1, pravilo=["A1", "G8"], vid="правило", period="full", gorizont=1, nakop_pary_full=[1, 2], nakop_pary_T2019=0, nakop_chisla_full=[1, 2], nakop_chisla_T2019=0))
    k1p.to_csv(tmp_path / "POPYTKI.csv", index=False)
    k1o.to_csv(tmp_path / "OTKRYTIYA.csv", index=False)
    rez = pd.DataFrame([dict(pravilo=v, h=h, period=per, m17=0.3) for v in ("G8", "G8_Ea", "G8_L_k", "G7p", "G8p") for h in (1, 5) for per in ("full", "T2019", "full_bez2022")])
    per = pd.DataFrame(dict(h=[1, 1, 1], pul="urezannyj", srez=["2017_2025", "2026_yan_fev", "2017_2025"], ryad=["G8p", "G8p", "G7p"], m17=0.3))
    pop, otk = T.popytki_otkrytiya(dict(REZ=rez, PERIOD_2026=per), tmp_path, "G8_Ea")
    assert not pop["pravilo"].isin(["G7p", "G8p"]).any()  # Г7п (уже в круге 7) и алиас Г8п — не новые числа
    assert set(pop.loc[pop["pometka"].str.startswith("справочно"), "pravilo"]) == {"G8p_urez_pul"} and len(pop) == 3 * 6 + 2
    assert set(pop.loc[pop["pravilo"] == "G8_L_k", "pometka"]) == {T.POMETKI_SPRAV["G8_L_k"]} and set(otk["period"]) == {"full", "T2019"} and (otk["krug"] == 8).all()
    assert dict(zip(otk["pravilo"], otk["vid"])) == {"G8": "основное", "G8_Ea": "просмотр", "G8_L_k": "контроль", "G8p_urez_pul": "просмотр"}
    assert otk["nakop_pary_full"].iloc[-1] == 2 + 2 + 1 and otk["nakop_pary_T2019"].iloc[-1] == 3  # новые пары full: G8_Ea, G8_L_k, G8p_urez_pul ((G8, full) уже была); T2019: G8, G8_Ea, G8_L_k
    pop0, _ = T.popytki_otkrytiya(dict(REZ=rez, PERIOD_2026=per), tmp_path, "G7p")
    assert not pop0["pravilo"].str.endswith("_urez_pul").any()  # Г8п = Г7п: на урезанном пуле новых чисел нет


def test_ryady_g8_i_g8p_stolbcy_loss_i_srezy():
    P = pd.DataFrame(dict(ticker="A", date=pd.to_datetime(["2018-12-28", "2019-03-01", "2019-12-30"]), tp=pd.to_datetime(["2018-12-31", "2019-03-04", "2020-01-09"]), rv=[2e-4, 1e-4, 3e-4],
                          f_G8=[1e-4, 1e-4, 2e-4], f_G8_Ea=[1.5e-4, 1e-4, 2e-4]))
    R = {per: {h: dict(P=P) for h in (1, 5, 22)} for per in ("full", "T2019")}
    ry = T.ryady(R, "G8_Ea")
    assert len(ry) == 12 and list(ry["G8_full_h1"].columns) == ["ticker", "date", "tp", "f", "rv", "loss"]
    assert len(ry["G8_full_h1"]) == 3 and len(ry["G8_T2019_h5"]) == 2 and (ry["G8_T2019_h5"]["date"].dt.year == 2019).all()
    np.testing.assert_allclose(ry["G8_full_h1"]["loss"], metr.qlike(ry["G8_full_h1"]["f"], ry["G8_full_h1"]["rv"]))
    assert ry["G8p_full_h1"]["f"].iloc[0] == 1.5e-4 and ry["G8_full_h1"]["f"].iloc[0] == 1e-4  # Г8п — цепочка принятых слоёв, Г8 — все


def test_svod_list_k8_dobavlyaetsya_posle_k7_i_povtor_nichego_ne_dublirue(tmp_path):
    assert SV.LISTY_ITOG7[-1] == ("k7", "krug_7", "K10") and SV.LISTY_ITOG8[-1] == ("k8", "krug_8", "K11") and SV.LISTY_ITOG8[:-1] == SV.LISTY_ITOG7
    pop = pd.DataFrame(dict(nomer=[1, 2], krug=1, kartochka="K01", pravilo=["A1", "A2"], gorizont=1, period=["full", "full"], m17=[0.4, 0.37], pometka="x"))
    otk = pd.DataFrame(dict(nomer=[1, 2], krug=1, pravilo=["A1", "A2"], vid="правило", period="full", gorizont=1, nakop_pary_full=[1, 2], nakop_pary_T2019=0, nakop_chisla_full=[1, 2], nakop_chisla_T2019=0))
    pop.to_csv(tmp_path / "POPYTKI.csv", index=False)
    otk.to_csv(tmp_path / "OTKRYTIYA.csv", index=False)
    d = tmp_path / "krug_8"
    d.mkdir()
    sp = pd.DataFrame(dict(nomer=[1, 2, 3], krug=8, kartochka="K11", pravilo=["G8", "G8", "G8_Ea"], gorizont=[1, 5, 5], period=["full", "full", "T2019"], m17=[0.29, 0.56, 0.34], pometka="p"))
    so = pd.DataFrame(dict(nomer=[1, 2, 3], krug=8, pravilo=sp["pravilo"], vid="основное", period=sp["period"], gorizont=sp["gorizont"], nakop_pary_full=9, nakop_pary_T2019=9, nakop_chisla_full=9, nakop_chisla_T2019=9))
    sp.to_csv(d / "POPYTKI_k8.csv", index=False)
    so.to_csv(d / "OTKRYTIYA_k8.csv", index=False)
    k8 = SV.LISTY_ITOG8[-1:]
    assert SV.svod(tmp_path, k8) == {"k8": "нет файлов"}
    (d / "OTCHET.md").write_text("x", encoding="utf-8")
    assert SV.svod(tmp_path, k8) == {"k8": "добавлен"}
    snimok = ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes())
    assert SV.svod(tmp_path, k8) == {"k8": "уже есть"}
    assert ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes()) == snimok
    p, o2 = pd.read_csv(tmp_path / "POPYTKI.csv"), pd.read_csv(tmp_path / "OTKRYTIYA.csv")
    assert p["nomer"].tolist() == list(range(1, 6)) and o2["nomer"].tolist() == list(range(1, 6)) and p["kartochka"].tolist()[2:] == ["K11"] * 3
    assert o2[["nakop_pary_full", "nakop_pary_T2019", "nakop_chisla_full", "nakop_chisla_T2019"]].iloc[-1].tolist() == [3, 1, 4, 1]


def test_zapisannye_tablicy_vnutrenne_soglasovany():
    if not (T.OUT_T / "PERIOD_2026.csv").exists():
        pytest.skip("таблицы круга 8 не посчитаны")
    rez, per = pd.read_csv(T.OUT_T / "REZ.csv"), pd.read_csv(T.OUT_T / "PERIOD_2026.csv")
    a = rez[(rez["pravilo"] == "G7p") & (rez["period"] == "full")].set_index("h")["m17"]
    b = per[(per["pul"] == "polnyj") & (per["srez"] == "2017_2025") & (per["ryad"] == "G7p")].set_index("h")["m17"]
    np.testing.assert_allclose(a.sort_index(), b.sort_index(), rtol=1e-12)  # Г7п на полном пуле в двух таблицах — одно число
    k7 = pd.read_csv(G7.OUT_T / "REZ.csv")
    a7 = k7[(k7["pravilo"] == "G7p") & (k7["period"] == "full")].set_index("h")["m17"]
    np.testing.assert_allclose(a.sort_index(), a7.sort_index(), rtol=1e-9)  # и то же число, что в круге 7
    n = per[(per["srez"] == "2026_yan_fev") & (per["pul"] == "urezannyj") & (per["ryad"] == "G7p")].set_index("h")["n_strok"]
    assert n.to_dict() == {1: 442, 5: 374, 22: 85}  # строк 2026 года (05.01–03.02) по горизонтам
    assert PL.MIN_DAT == 126 and PL.POLURASPAD == 22
