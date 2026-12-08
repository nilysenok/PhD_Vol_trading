"""Круг 7 (Z10, К10): цепочка Г7 = В4(ДК(Э+(Д(пул + О)))) — состав вариантов на синтетике, «прогноз на d не меняется при подмене будущего» (синтетика и настоящие ряды: март 2025 и сентябрь),
мутация (а) на уровне цепочки; правило принятия слоёв, имя Г7п, контроль ДК, таблицы (шесть чисел и планки), реестры, свод листа k7."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug6_g6 as G6, krug7_g7 as G, krug7_tabl as T, metr, smes as S, svod_reestrov as SV
from tests.gl3v_gibrid.test_krug5_g5 import sint_df

DATY = ("2019-03-15", "2019-09-13")


@lru_cache(maxsize=None)
def sint_o():
    """Синтетика круга 5 + ряд О (`f_xgb_opora_dev`, h22-пул): отличается от компонент, чтобы слой О менял прогноз."""
    df, cols, cal = sint_df()
    rng = np.random.default_rng(5)
    df = df.assign(**{G.OPORA: df[cols[0]].to_numpy() * np.exp(rng.normal(0.1, 0.1, len(df)))})
    return df, cols, list(cols) + [G.OPORA]


# ---- состав вариантов ------------------------------------------------------------------------------------------------------------------------
def test_varianty_bez_o_sovpadayut_s_polnymi_i_g6p_sovpadaet_s_krugom6():
    df, cols, _ = sint_o()
    r = G.schitat_h(1, df, cols, list(cols))["F"]
    assert (r["G7_O"] == r["G6p"]).all() and (r["G7_O_DK"] == r["G7_DK"]).all() and (r["G7_O_V4"] == r["G7_V4"]).all() and (r["G7"] == r["G7_DK_V4"]).all()  # пул без О — слой О пуст
    np.testing.assert_array_equal(r["G6p"], G6.schitat_h(1, df, cols)["F"]["G6_DV"])  # Г6п = цепочка круга 6 без Ку
    assert all(np.isfinite(v).all() and (v > 0).all() for k, v in r.items())
    assert np.abs(r["G7_DK"] / r["G6p"] - 1).max() > 1e-6  # ДК на синтетике (гэпы есть) не пуст
    np.testing.assert_array_equal(r["G7_V4"], r["G6p"])  # в календаре синтетики (будни) рабочих суббот нет: априор a = 1, В4 = В2 (непустой В4 — в test_krug7_v4)


def test_s_o_varianty_menyayutsya_tolko_s_o():
    df, cols, cols_o = sint_o()
    r = G.schitat_h(1, df, cols, cols_o)["F"]
    assert np.abs(r["G7_O"] / r["G6p"] - 1).max() > 1e-6
    assert np.abs(r["G7_DK"] / r["G6p"] - 1).max() > 1e-6
    np.testing.assert_array_equal(r["G7_DK"], G.schitat_h(1, df, cols, list(cols))["F"]["G7_DK"])  # без О в варианте — пул без О


def test_dk_stroki_bez_gejpa_ne_menyayutsya_dvm_i_forma_dk_s_c_ravnym_1():
    df, cols, _ = sint_o()
    r = G.schitat_h(1, df, cols, list(cols))["F"]
    bez = (df["div_s_gap_tp"] != 1).to_numpy()
    np.testing.assert_array_equal(r["G7_DK"][bez], r["G6p"][bez])  # c действует только на слагаемом g² строк гэпа
    np.testing.assert_array_equal(r["G7_DKc1"][bez], r["G6p"][bez])  # справочный вариант c ≡ 1 — тоже только на строках гэпа
    assert np.abs(r["G7_DKc1"][~bez] / r["G7_DK"][~bez] - 1).max() > 1e-9  # на строках гэпа c ≠ 1 меняет прогноз


# ---- утечка ------------------------------------------------------------------------------------------------------------------------------------
def test_utechka_cepochki_sintetika_i_mutaciya_a(monkeypatch):
    df, cols, cols_o = sint_o()
    assert G.utechka(df, cols, cols_o, DATY, 1) == 0.0  # прогноз всех вариантов на d не меняется при подмене rv (tp > d), признаков и рядов пула (date > d)
    with monkeypatch.context() as mp:  # (а) в оценку c, априора и множителей входят строки с tp до d + 30 дней
        mp.setattr(S, "chislo_izvestnyh", lambda tp, dd: np.searchsorted(tp, np.asarray(dd) + np.timedelta64(30, "D"), side="right"))
        assert G.utechka(df, cols, cols_o, DATY, 1) > 1e-9


def test_utechka_slojev_dk_v4_na_sintetike():
    df, cols, _ = sint_o()
    x = df[["ticker", "date", "tp", "rv", "vyh_d", "vyh_tp", "div_s_gap_tp", "div_s_g2", *cols[:3]]].rename(columns=dict(zip(cols[:3], G.PP.BAZA)))
    assert G.utechka_sloi(x, DATY) == 0.0


def test_utechka_real_dve_daty_mart_2025():
    if not (G.PANEL_R7 / "PANEL_R7_full_h22.parquet").exists():
        pytest.skip("нет панелей panel_r7")
    assert "2025-03-07" in G.TOCHKI_UTECHKI and len(G.TOCHKI_UTECHKI) == 2
    u = G.utechka_real()
    assert set(u) == {"cepochka_h1", "cepochka_h22", "sloi"} and all(v == 0.0 for v in u.values())  # настоящие ряды: цепочка h1, h22 (с О) и слои на всей истории h1


# ---- правило принятия ------------------------------------------------------------------------------------------------------------------------
def rez_df(m17: dict) -> pd.DataFrame:
    """m17: {(вариант, h, срез): число}; базовые значения Г6п = 1; слои ниже на full и равны на T2019."""
    rows = []
    for v in ("G6p", "G7_O", "G7_DK", "G7_V4"):
        for h in (1, 5, 22):
            for per, base in (("full", 0.9 if v != "G6p" else 1.0), ("T2019", 1.0)):
                rows.append(dict(pravilo=v, h=h, period=per, m17=m17.get((v, h, per), base)))
    return pd.DataFrame(rows)


def izm_vse(**kw):
    return {(L, h): kw.get(L, True) for L in ("O", "DK", "V4") for h in (1, 5, 22)}


def ctl_vse(ok=True):
    return {h: dict(blizok_k_nulyu=ok) for h in (1, 5, 22)}


def test_prinyatie_izvestnye_otvety():
    p = T.prinyatie(rez_df({}), izm_vse(), ctl_vse())
    assert all(p[L]["prinyat"] for L in p)  # все слои ниже на full, не выше на т2019, контроль ДК пройден
    assert not T.prinyatie(rez_df({}), izm_vse(), ctl_vse(False))["DK"]["prinyat"] and T.prinyatie(rez_df({}), izm_vse(), ctl_vse(False))["V4"]["prinyat"]  # контроль — только для ДК
    p = T.prinyatie(rez_df({("G7_V4", 22, "T2019"): 1.0 + 1e-6}), izm_vse(), ctl_vse())
    assert not p["V4"]["prinyat"] and not p["V4"]["t2019_ne_vyshe"] and p["O"]["prinyat"]  # выше на т2019 хотя бы на одном горизонте
    p = T.prinyatie(rez_df({("G7_O", 5, "full"): 1.0}), izm_vse(), ctl_vse())
    assert not p["O"]["prinyat"] and not p["O"]["full_nizhe"]  # равен Г6п на full — не ниже


def test_prinyatie_pustoj_sloj_na_gorizonte_ne_uchityvaetsya_a_pustoj_vezde_ne_prinyat():
    izm = izm_vse() | {("O", 1): False, ("O", 5): False}  # О не пуст только на h22 (как на данных)
    p = T.prinyatie(rez_df({("G7_O", 1, "full"): 1.0, ("G7_O", 5, "full"): 1.0}), izm, ctl_vse())
    assert p["O"]["prinyat"] and p["O"]["ne_pust_na"] == [22]  # h1, h5 с равными значениями (слой пуст) решение не меняют
    izm0 = izm_vse() | {("O", h): False for h in (1, 5, 22)}
    assert not T.prinyatie(rez_df({}), izm0, ctl_vse())["O"]["prinyat"]  # везде пуст — не принят


def test_imya_g7p_i_kontrol_itog_i_izmenil():
    pr = lambda *s: {L: dict(prinyat=bool(x)) for L, x in zip(("O", "DK", "V4"), s)}  # noqa: E731
    assert [T.imya_g7p(pr(*s)) for s in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1))] == ["G6p", "G7_O", "G7_DK", "G7_V4", "G7_O_DK", "G7_O_V4", "G7_DK_V4", "G7"]
    k = lambda ch, n=50: pd.DataFrame(dict(d0=pd.to_datetime(["2025-12-01"]), n_izvestnyh=[n], c_hat=[ch], c=[1.0]))  # noqa: E731
    assert T.kontrol_itog(k(0.1))["blizok_k_nulyu"] and T.kontrol_itog(k(0.25))["blizok_k_nulyu"] and not T.kontrol_itog(k(0.26))["blizok_k_nulyu"]
    assert not T.kontrol_itog(k(float("nan"), 0))["blizok_k_nulyu"]  # строк контроля нет — не пройден
    P = pd.DataFrame({"f_G6p": [1.0, 2.0], "f_G7_O": [1.0, 2.0], "f_G7_DK": [1.0, 2.0 * (1 + 1e-9)], "f_G7_V4": [1.0, 2.0 * (1 + 1e-13)]})
    assert T.izmenil(P) == {"O": False, "DK": True, "V4": False}


# ---- шесть чисел и планки, реестры, ряды, свод ----------------------------------------------------------------------------------------------
def tmp_rez_znach(tmp_path, m17_full, m17_t19, p2, holm):
    rows, z = [], []
    cel = {("full", 1): 0.292, ("full", 5): 0.469, ("full", 22): 0.678, ("T2019", 1): 0.207, ("T2019", 5): 0.293, ("T2019", 22): 0.310}
    for h in (1, 5, 22):
        for per, m in (("full", m17_full[h]), ("T2019", m17_t19[h]), ("full_bez2022", 0.3)):
            c = cel.get((per, h), np.nan)
            rows.append(dict(pravilo="G7", h=h, period=per, m17=m, cel=c, ot_celi_pct=100 * (m / c - 1), ot_g6p_pct=0.0, ot_luchshej=m - 0.9 if per != "full_bez2022" else 0.0, ot_luchshej_pct=0.0))
        z += [dict(pravilo=v, period="full", h=h, p2=p2[h], p2_holm3=holm[h]) for v in ("G7", "G7p")]
    pd.DataFrame(rows).assign(pravilo="G7").to_csv(tmp_path / "REZ.csv", index=False)
    pd.concat([pd.DataFrame(rows).assign(pravilo="G7p"), pd.read_csv(tmp_path / "REZ.csv")]).to_csv(tmp_path / "REZ.csv", index=False)
    pd.DataFrame(z).to_csv(tmp_path / "ZNACH.csv", index=False)


def test_shest_chisel_planki_izvestnyj_otvet_i_oshibki(tmp_path):
    lo = {1: 0.29, 5: 0.46, 22: 0.67}
    t19 = {1: 0.20, 5: 0.29, 22: 0.30}
    tmp_rez_znach(tmp_path, lo, t19, {h: 0.001 for h in lo}, {h: 0.003 for h in lo})
    s = T.shest_chisel(tmp_path)
    assert "G7: планка 0 да; 1 да; 2 да (Холм 3: да); 3: 6 из 6" in s and "G7p: планка 0 да; 1 да; 2 да (Холм 3: да); 3: 6 из 6" in s
    hi = {1: 0.31, 5: 0.61, 22: 0.71}  # выше планок 1; цели не взяты
    tmp_rez_znach(tmp_path, hi, {h: 0.4 for h in hi}, {1: 0.02, 5: 0.001, 22: 0.001}, {1: 0.06, 5: 0.003, 22: 0.003})
    s = T.shest_chisel(tmp_path)
    assert "G7: планка 0 да; 1 нет; 2 нет (Холм 3: нет); 3: 0 из 6" in s
    tmp_rez_znach(tmp_path, lo, t19, {h: 0.001 for h in lo}, {1: 0.003, 5: 0.003, 22: 0.02})  # p < 0,01 без поправки, но Холм на 3 не выдержан на h22
    assert "2 да (Холм 3: нет)" in T.shest_chisel(tmp_path)


def test_otkrytiya_schet_novyh_par_i_srezov_vne_full_t2019(tmp_path):
    k1p = pd.DataFrame(dict(nomer=[1, 2], krug=1, kartochka="K01", pravilo=["A1", "G7"], gorizont=1, period=["full", "full"], m17=0.4, pometka="x"))
    k1o = pd.DataFrame(dict(nomer=[1, 2], krug=1, pravilo=["A1", "G7"], vid="правило", period="full", gorizont=1, nakop_pary_full=[1, 2], nakop_pary_T2019=0, nakop_chisla_full=[1, 2], nakop_chisla_T2019=0))
    k1p.to_csv(tmp_path / "POPYTKI.csv", index=False)
    k1o.to_csv(tmp_path / "OTKRYTIYA.csv", index=False)
    rez = pd.DataFrame([dict(pravilo=v, h=h, period=per, m17=0.3) for v in ("G7", "G7_DK", "G7_DKc1", "G6p", "G7p") for h in (1, 5) for per in ("full", "T2019", "full_bez2022")])
    per = pd.DataFrame(dict(h=[1, 1], pul="urezannyj", srez=["2017_2025", "2026_yan_fev"], ryad=["G7p", "G7p"], m17=0.3))
    pop, otk = T.popytki_otkrytiya(dict(REZ=rez, PERIOD_2026=per), tmp_path)
    assert not pop["pravilo"].isin(["G6p", "G7p"]).any()  # Г6п и алиас Г7п — не новые числа
    assert set(pop.loc[pop["pometka"].str.startswith("справочно"), "pravilo"]) == {"G7_DKc1", "G7p_urez_pul"} and len(pop) == 20
    assert set(otk["period"]) == {"full", "T2019"} and (otk["krug"] == 7).all()  # full_bez2022 и 2026 — не в счёте
    assert otk["nakop_pary_full"].iloc[-1] == 2 + 3 and otk["nakop_pary_T2019"].iloc[-1] == 3  # новые пары full: G7_DK, G7_DKc1, G7p_urez_pul ((G7, full) уже была); T2019: G7, G7_DK, G7_DKc1
    assert otk["nakop_chisla_full"].iloc[-1] == 2 + 7 and otk["nakop_chisla_T2019"].iloc[-1] == 6  # числа: пара × горизонт (h1, h5)


def test_ryady_g7_i_g7p_stolbcy_loss_i_srezy():
    P = pd.DataFrame(dict(ticker="A", date=pd.to_datetime(["2018-12-28", "2019-03-01", "2019-12-30"]), tp=pd.to_datetime(["2018-12-31", "2019-03-04", "2020-01-09"]), rv=[2e-4, 1e-4, 3e-4],
                          f_G7=[1e-4, 1e-4, 2e-4], f_G7_DK=[1.5e-4, 1e-4, 2e-4]))
    R = {per: {h: dict(P=P) for h in (1, 5, 22)} for per in ("full", "T2019")}
    ry = T.ryady(R, "G7_DK")
    assert len(ry) == 12 and list(ry["G7_full_h1"].columns) == ["ticker", "date", "tp", "f", "rv", "loss"]
    assert len(ry["G7_full_h1"]) == 3 and len(ry["G7_T2019_h5"]) == 2 and (ry["G7_T2019_h5"]["date"].dt.year == 2019).all()
    np.testing.assert_allclose(ry["G7_full_h1"]["loss"], metr.qlike(ry["G7_full_h1"]["f"], ry["G7_full_h1"]["rv"]))
    assert ry["G7p_full_h1"]["f"].iloc[0] == 1.5e-4 and ry["G7_full_h1"]["f"].iloc[0] == 1e-4  # Г7п — цепочка принятых слоёв, Г7 — все


def test_svod_list_k7_dobavlyaetsya_posle_k6_i_povtor_nichego_ne_dublirue(tmp_path):
    assert SV.LISTY_ITOG[-1] == ("k6", "krug_6", "K09") and SV.LISTY_ITOG7[-1] == ("k7", "krug_7", "K10") and SV.LISTY_ITOG7[:-1] == SV.LISTY_ITOG
    pop = pd.DataFrame(dict(nomer=[1, 2], krug=1, kartochka="K01", pravilo=["A1", "A2"], gorizont=1, period=["full", "full"], m17=[0.4, 0.37], pometka="x"))
    otk = pd.DataFrame(dict(nomer=[1, 2], krug=1, pravilo=["A1", "A2"], vid="правило", period="full", gorizont=1, nakop_pary_full=[1, 2], nakop_pary_T2019=0, nakop_chisla_full=[1, 2], nakop_chisla_T2019=0))
    pop.to_csv(tmp_path / "POPYTKI.csv", index=False)
    otk.to_csv(tmp_path / "OTKRYTIYA.csv", index=False)
    d = tmp_path / "krug_7"
    d.mkdir()
    sp = pd.DataFrame(dict(nomer=[1, 2, 3], krug=7, kartochka="K10", pravilo=["G7", "G7", "G7_DK"], gorizont=[1, 5, 5], period=["full", "full", "T2019"], m17=[0.29, 0.56, 0.34], pometka="p"))
    so = pd.DataFrame(dict(nomer=[1, 2, 3], krug=7, pravilo=sp["pravilo"], vid="основное", period=sp["period"], gorizont=sp["gorizont"], nakop_pary_full=9, nakop_pary_T2019=9, nakop_chisla_full=9, nakop_chisla_T2019=9))
    sp.to_csv(d / "POPYTKI_k7.csv", index=False)
    so.to_csv(d / "OTKRYTIYA_k7.csv", index=False)
    k7 = SV.LISTY_ITOG7[-1:]
    assert SV.svod(tmp_path, k7) == {"k7": "нет файлов"}
    (d / "OTCHET.md").write_text("x", encoding="utf-8")
    assert SV.svod(tmp_path, k7) == {"k7": "добавлен"}
    snimok = ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes())
    assert SV.svod(tmp_path, k7) == {"k7": "уже есть"}
    assert ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes()) == snimok
    p, o2 = pd.read_csv(tmp_path / "POPYTKI.csv"), pd.read_csv(tmp_path / "OTKRYTIYA.csv")
    assert p["nomer"].tolist() == list(range(1, 6)) and o2["nomer"].tolist() == list(range(1, 6)) and p["kartochka"].tolist()[2:] == ["K10"] * 3
    assert o2[["nakop_pary_full", "nakop_pary_T2019", "nakop_chisla_full", "nakop_chisla_T2019"]].iloc[-1].tolist() == [3, 1, 4, 1]


def test_zapisannye_tablicy_vnutrenne_soglasovany():
    import models_v2.gl3v.gibrid.krug7_tabl as TT
    if not (TT.OUT_T / "PERIOD_2026.csv").exists():
        pytest.skip("таблицы круга 7 не посчитаны")
    rez, per = pd.read_csv(TT.OUT_T / "REZ.csv"), pd.read_csv(TT.OUT_T / "PERIOD_2026.csv")
    a = rez[(rez["pravilo"] == "G6p") & (rez["period"] == "full")].set_index("h")["m17"]
    b = per[(per["pul"] == "polnyj") & (per["srez"] == "2017_2025") & (per["ryad"] == "G6p")].set_index("h")["m17"]
    np.testing.assert_allclose(a.sort_index(), b.sort_index(), rtol=1e-12)  # Г6п на полном пуле в двух таблицах — одно число
    n = per[(per["srez"] == "2026_yan_fev") & (per["pul"] == "urezannyj") & (per["ryad"] == "G7p")].set_index("h")["n_strok"]
    assert n.to_dict() == {1: 442, 5: 374, 22: 85}  # строк 2026 года (05.01–03.02) по горизонтам
