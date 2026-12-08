"""Круг 10 (Z15, К13): цепочка Г10 = Г7п с Р, М и Т — состав вариантов на синтетике, порядок слоёв (пул с Р → ансамбль → М → Т → ДК и В4), Р пуст при том же пуле, «прогноз на d не меняется при подмене будущего»
(синтетика; настоящие ряды — окна января 2022 и субботы 13.09.2025, М и Т на всей истории, Р на настоящих источниках); мутации (б), (в) на уровне цепочки; правило принятия, Г10п, шесть чисел и планки, реестры, ряды, свод листа k10."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug6_g6 as G6, krug7_g7 as G7, krug10_g10 as G, krug10_tabl as T, metr, pravila_ea as EA, pravila_m as PM, pravila_p as PP, pravila_r as PR, pravila_t as PT, svod_reestrov as SV
from models_v2.gl3v.gibrid import krug5_g5 as G5
from tests.gl3v_gibrid.test_krug5_g5 import sint_df

DATY = ("2019-09-13", "2019-11-15")  # на синтетике λ и μ действуют с июня 2019 года (126 известных дат)


@lru_cache(maxsize=None)
def sint10():
    """Синтетика h1 с Р: к df круга 5 добавлены столбцы f_h5_*, f_h22_* (прогнозы тех же дат со своим шумом)."""
    df, cols, _ = sint_df()
    rng = np.random.default_rng(11)
    src = {g: df[["ticker", "date"]].assign(**{f"f_{m}": df[f"f_{m}"].to_numpy() * np.exp(rng.normal(0, 0.25, len(df))) for m in PR.MODELI}) for g in (5, 22)}
    d2 = PR.sobrat(1, df, src)
    return d2, list(cols), list(cols) + PR.imena(1)


@lru_cache(maxsize=None)
def sint10_r():
    df, cols, cols_r = sint10()
    return G.schitat_h(1, df, cols, cols_r)


# ---- состав и порядок слоёв -------------------------------------------------------------------------------------------------------------------
def test_sostav_variantov_i_ekstra():
    r = sint10_r()
    assert list(r["F"]) == list(T.VARIANTY) == ["G7p", "G10_R", "G10_M", "G10_T", "G10_RM", "G10_RT", "G10_MT", "G10", "G10_M_k", "G10_T_k"]
    assert all(np.isfinite(v).all() and (v > 0).all() for v in r["F"].values())
    assert set(r["ekstra"]) == {"lam_G10_M", "lam_G10_RM", "lam_G10_MT", "lam_G10", "mu_G10_T", "mu_G10_RT", "mu_G10_MT", "mu_G10"}
    assert max(r["ekstra"]["lam_G10"].max(), r["ekstra"]["mu_G10"].max()) > 0 and r["cols"] == sint10()[2]
    for k in list(r["F"])[1:]:
        assert np.abs(r["F"][k] / r["F"]["G7p"] - 1).max() > 1e-6  # каждый вариант на синтетике не пуст


def test_g7p_sovpadaet_s_g7_i_poryadok_sloev_r_m_t_potom_dk_v4():
    df, cols, cols_r = sint10()
    r = sint10_r()
    c = G6.kontekst(df)
    r0 = EA.pravila(G5.dd_df(df, cols), df, cols, True)
    E, E0 = EA.ansambli(r0, 0, 0)
    np.testing.assert_array_equal(r["F"]["G7p"], G7.cepochka7(E, E0, c, 1, 1)[0])  # Г7п круга 9 — без Р, М, Т, побитно
    rr = EA.pravila(G5.dd_df(df, cols_r), df, cols_r, True)
    E, E0 = EA.ansambli(rr, 0, 0)
    tid, date, tp, rv = c["a"]
    M = PM.sloj_m(date, tp, rv, tid, E, E0)
    Tm = PT.sloj_t(date, tp, rv, tid, M["E"], M["E0"])  # Т — на выходе М
    np.testing.assert_array_equal(r["F"]["G10"], G7.cepochka7(Tm["E"], Tm["E0"], c, 1, 1)[0])  # затем слои выходных сессий и дивидендное слагаемое — на Э*, Э⁰*
    np.testing.assert_array_equal(r["ekstra"]["lam_G10"], M["lam_row"])
    np.testing.assert_array_equal(r["ekstra"]["mu_G10"], Tm["mu_row"])
    assert np.abs(r["F"]["G10"] / G7.cepochka7(M["E"], M["E0"], c, 1, 1)[0] - 1).max() > 1e-6  # Т действует после М


def test_r_pust_pri_tom_zhe_pule_i_kontrol_ne_menyaet_g7p():
    df, cols, _ = sint10()
    r = G.schitat_h(22, df, cols, cols)  # пул без Р (как h22): варианты с Р совпадают с вариантами без Р побитно
    for a, b in (("G10_R", "G7p"), ("G10_RM", "G10_M"), ("G10_RT", "G10_T"), ("G10", "G10_MT")):
        np.testing.assert_array_equal(r["F"][a], r["F"][b])


def test_kontrol_m_i_t_otlichayutsya_ot_nastoyashchego_sloya():
    r = sint10_r()
    for a, b in (("G10_M_k", "G10_M"), ("G10_T_k", "G10_T")):
        assert np.abs(r["F"][a] / r["F"][b] - 1).max() > 1e-6 and np.abs(r["F"][a] / r["F"]["G7p"] - 1).max() > 1e-6


# ---- утечка -----------------------------------------------------------------------------------------------------------------------------------
def test_utechka_cepochki_sintetika_dve_daty_i_mutacii_b_v(monkeypatch):
    df, cols, cols_r = sint10()
    assert G.utechka(df, cols, cols_r, DATY, 1) == 0.0  # все варианты, λ и μ на строках ≤ d не меняются при подмене будущего (в том числе рядов Р)
    base = PM.rynok_srednee
    with monkeypatch.context() as mp:  # (б) рыночное среднее включает следующую дату
        mp.setattr(PM, "rynok_srednee", lambda lnF, dj, T_: 0.5 * (base(lnF, dj, T_) + np.r_[base(lnF, dj, T_)[1:], base(lnF, dj, T_)[-1]]))
        assert G.utechka(df, cols, cols_r, DATY, 1) > 1e-9
    with monkeypatch.context() as mp:  # (б) a_i по всей выборке
        mp.setattr(PM, "a_bumagi", lambda dev, tid: pd.Series(np.asarray(dev, float)).groupby(np.asarray(tid)).transform("mean").to_numpy())
        assert G.utechka(df, cols, cols_r, DATY, 1) > 1e-9
    with monkeypatch.context() as mp:  # (в) сглаживание с прогнозом следующей даты
        mp.setattr(PT, "predyduschee", lambda X, s, t, perm=None: np.broadcast_to(X[min(t + 1, len(X) - 1)], s.shape))
        assert G.utechka(df, cols, cols_r, DATY, 1) > 1e-9


def test_utechka_mt_na_vsej_istorii_sintetika():
    df, cols, _ = sint10()
    u = G.utechka_mt(df[["ticker", "date", "tp", "rv", "vyh_d", "vyh_tp", "div_s_gap_tp", "div_s_g2", *PP.BAZA]], DATY)
    assert u["ocenka"] == 0.0 and u["prinud"] == 0.0 and u["aktiven"] == 1.0  # принудительные λ = μ = 0,5 меняют ряд — проверка не вхолостую


def test_mutaciya_d_na_cepochke_g2_ne_smeshivaetsya_s_sloem(monkeypatch):
    df, cols, cols_r = sint10()
    c = G6.kontekst(df)
    gap = c["gap"] == 1
    r = sint10_r()
    with monkeypatch.context() as mp:
        mp.setattr(PM, "vhod_sloya", lambda E, E0: E)  # слой применён к ансамблю с g²
        m = G.schitat_h(1, df, cols, cols_r)
    assert gap.any() and np.abs(m["F"]["G10_M"][gap] / r["F"]["G10_M"][gap] - 1).max() > 1e-4  # слой, применённый к ансамблю с g², меняет прогноз на строках гэпа: тест ловит мутацию (д)


def test_utechka_real_dve_daty_yanvar_2022_i_subbota_2025():
    if not (G7.PANEL_R7 / "PANEL_R7_full_h22.parquet").exists():
        pytest.skip("нет панелей panel_r7")
    u = G.utechka_real()
    assert set(u) == {"cepochka_h1_2022", "cepochka_h1_2025", "cepochka_h22_2022", "cepochka_h22_2025", "mt_ocenka", "mt_prinud", "aktiven_mt", "r_istochniki", "r_protiv_paneli_h22"}
    assert u["aktiven_mt"] == 1.0 and all(v == 0.0 for k, v in u.items() if k != "aktiven_mt")
    p = G7.pan7("full", 1)
    d13 = p[p["date"] == pd.Timestamp("2025-09-13")]
    assert len(d13) > 0 and (d13["vyh_d"] == 1).all() and (d13["vyh_tp"] == 1).all()  # 13.09.2025 — сессия выходного дня


# ---- правило принятия -------------------------------------------------------------------------------------------------------------------------
def rez_df(m17: dict, kontrol: float = 1.01) -> pd.DataFrame:
    """m17: {(вариант, h, срез): число}; Г7п = 1; слои ниже на full (0,9) и равны на T2019; контроль каждого слоя выше Г7п (1,01)."""
    rows = []
    for v in ("G7p", "G10_R", "G10_M", "G10_T", "G10_M_k", "G10_T_k"):
        for h in (1, 5, 22):
            for per, base in (("full", 1.0 if v == "G7p" else (kontrol if v.endswith("_k") else 0.9)), ("T2019", 1.0)):
                rows.append(dict(pravilo=v, h=h, period=per, m17=m17.get((v, h, per), base)))
    return pd.DataFrame(rows)


def prin(m17=None, izm=None, kontrol=1.01):
    r = rez_df(m17 or {}, kontrol)
    return T.prinyatie(r, izm or {(L, h): True for L in T.SLOI for h in (1, 5, 22)}, T.kontrol(r))


def test_prinyatie_izvestnye_otvety():
    p = prin()
    assert all(p[L]["prinyat"] for L in T.SLOI) and T.imya_g10p(p) == "G10" and "контроля Р карточка не задаёт" in p["R"]["prichina"]
    p = prin({("G10_M", 5, "full"): 1.0})  # равен Г7п — не ниже
    assert not p["M"]["prinyat"] and "на full не ниже Г7п: h5" in p["M"]["prichina"] and p["R"]["prinyat"] and T.imya_g10p(p) == "G10_RT"
    p = prin({("G10_T", 22, "T2019"): 1.0 + 1e-6})
    assert not p["T"]["prinyat"] and "на т2019 выше Г7п: h22" in p["T"]["prichina"] and T.imya_g10p(p) == "G10_RM"
    assert prin({("G10_T", 22, "T2019"): 1.0 + 1e-13})["T"]["prinyat"]  # допуск 1e-12
    p = prin(kontrol=0.95)  # контроль ниже Г7п — выигрыш не исчез; у Р контроля нет
    assert not p["M"]["prinyat"] and not p["T"]["prinyat"] and p["R"]["prinyat"] and "контроль дал выигрыш: h1, h5, h22" in p["M"]["prichina"] and T.imya_g10p(p) == "G10_R"
    p = prin({("G10_M_k", 5, "full"): 0.99})  # контроль — по каждому слою отдельно
    assert not p["M"]["prinyat"] and p["T"]["prinyat"]


def test_prinyatie_pustoj_sloj_na_gorizonte_i_na_vsex():
    izm = {(L, h): True for L in T.SLOI for h in (1, 5, 22)}
    izm |= {("R", 22): False}  # Р пуст на h22: условия по h22 не проверяются (на h22 Р «хуже» — не важно)
    p = prin({("G10_R", 22, "full"): 5.0, ("G10_R", 22, "T2019"): 5.0}, izm)
    assert p["R"]["prinyat"] and p["R"]["ne_pust_na"] == [1, 5]
    p = prin({("G10_R", 5, "full"): 5.0}, izm)
    assert not p["R"]["prinyat"]  # на горизонте, где слой не пуст, он выше — не принят
    p = prin(None, {(L, h): (L != "T") for L in T.SLOI for h in (1, 5, 22)})
    assert not p["T"]["prinyat"] and "слой пуст на всех горизонтах" in p["T"]["prichina"] and T.imya_g10p(p) == "G10_RM"


def test_imya_g10p_vosem_sostavov():
    pr = lambda *s: {L: dict(prinyat=bool(x)) for L, x in zip("RMT", s)}  # noqa: E731
    assert [T.imya_g10p(pr(*s)) for s in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1))] == ["G7p", "G10_R", "G10_M", "G10_T", "G10_RM", "G10_RT", "G10_MT", "G10"]


def test_izmenil_pustota_sloya_na_full():
    P = {h: pd.DataFrame(dict(f_G7p=[1.0, 2.0], f_G10_R=[1.0, 2.0] if h == 22 else [1.1, 2.0], f_G10_M=[1.0, 2.0 + 1e-13], f_G10_T=[1.0, 2.1])) for h in (1, 5, 22)}
    izm = T.izmenil(P)
    assert izm[("R", 22)] is False and izm[("R", 1)] is True and izm[("M", 1)] is False and izm[("T", 5)] is True  # 1e-13 — ниже порога 1e-12


# ---- шесть чисел, реестры, ряды, свод ---------------------------------------------------------------------------------------------------------
def tmp_rez_znach(tmp_path, m17_full, m17_t19, p2, holm):
    rows, z = [], []
    cel = {("full", 1): 0.292, ("full", 5): 0.469, ("full", 22): 0.678, ("T2019", 1): 0.207, ("T2019", 5): 0.293, ("T2019", 22): 0.310}
    for imya in ("G10", "G10p", "G7p"):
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
    for imya in ("G10", "G10p", "G7p"):
        assert f"{imya}: планка 0 да; 1 да; 2 да (Холм 3: да); 3: 6 из 6" in s
    hi = {1: 0.31, 5: 0.61, 22: 0.71}
    tmp_rez_znach(tmp_path, hi, {h: 0.4 for h in hi}, {1: 0.02, 5: 0.001, 22: 0.001}, {1: 0.06, 5: 0.003, 22: 0.003})
    assert "G10p: планка 0 да; 1 нет; 2 нет (Холм 3: нет); 3: 0 из 6" in T.shest_chisel(tmp_path)


def test_otkrytiya_schet_i_vid(tmp_path):
    k1p = pd.DataFrame(dict(nomer=[1, 2], krug=1, kartochka="K01", pravilo=["A1", "G10"], gorizont=1, period=["full", "full"], m17=0.4, pometka="x"))
    k1o = pd.DataFrame(dict(nomer=[1, 2], krug=1, pravilo=["A1", "G10"], vid="правило", period="full", gorizont=1, nakop_pary_full=[1, 2], nakop_pary_T2019=0, nakop_chisla_full=[1, 2], nakop_chisla_T2019=0))
    k1p.to_csv(tmp_path / "POPYTKI.csv", index=False)
    k1o.to_csv(tmp_path / "OTKRYTIYA.csv", index=False)
    rez = pd.DataFrame([dict(pravilo=v, h=h, period=per, m17=0.3) for v in ("G10", "G10_R", "G10_M_k", "G7p", "G10p") for h in (1, 5) for per in ("full", "T2019", "full_bez2022")])
    per = pd.DataFrame(dict(h=[1, 1, 1], pul="urezannyj", srez=["2017_2025", "2026_yan_fev", "2017_2025"], ryad=["G10p", "G10p", "G7p"], m17=0.3))
    pop, otk = T.popytki_otkrytiya(dict(REZ=rez, PERIOD_2026=per), tmp_path, "G10_M")
    assert not pop["pravilo"].isin(["G7p", "G10p"]).any() and set(pop["kartochka"]) == {"K13"} and (pop["krug"] == 10).all()
    assert set(pop.loc[pop["pometka"].str.startswith("справочно"), "pravilo"]) == {"G10p_urez_pul"} and len(pop) == 3 * 6 + 2
    assert set(pop.loc[pop["pravilo"] == "G10_M_k", "pometka"]) == {T.KONTROLI["G10_M_k"]} and set(otk["period"]) == {"full", "T2019"} and (otk["krug"] == 10).all()
    assert dict(zip(otk["pravilo"], otk["vid"])) == {"G10": "основное", "G10_R": "просмотр", "G10_M_k": "контроль", "G10p_urez_pul": "просмотр"}
    assert otk["nakop_pary_full"].iloc[-1] == 2 + 2 + 1 and otk["nakop_pary_T2019"].iloc[-1] == 3  # новые пары full: G10_R, G10_M_k, G10p_urez_pul ((G10, full) уже была); T2019: G10, G10_R, G10_M_k
    pop0, _ = T.popytki_otkrytiya(dict(REZ=rez, PERIOD_2026=per), tmp_path, "G7p")
    assert not pop0["pravilo"].str.endswith("_urez_pul").any()  # Г10п = Г7п: на пуле 2026 года новых чисел нет


def test_ryady_i_parametry():
    P = pd.DataFrame(dict(ticker="A", date=pd.to_datetime(["2018-12-28", "2019-03-01", "2019-12-30"]), tp=pd.to_datetime(["2018-12-31", "2019-03-04", "2020-01-09"]), rv=[2e-4, 1e-4, 3e-4],
                          f_G10=[1e-4, 1e-4, 2e-4], f_G10_M=[1.5e-4, 1e-4, 2e-4]))
    R = {per: {h: dict(P=P) for h in (1, 5, 22)} for per in ("full", "T2019")}
    ry = T.ryady(R, "G10_M")
    assert len(ry) == 12 and list(ry["G10_full_h1"].columns) == ["ticker", "date", "tp", "f", "rv", "loss"] and len(ry["G10_T2019_h5"]) == 2
    np.testing.assert_allclose(ry["G10_full_h1"]["loss"], metr.qlike(ry["G10_full_h1"]["f"], ry["G10_full_h1"]["rv"]))
    assert ry["G10p_full_h1"]["f"].iloc[0] == 1.5e-4 and ry["G10_full_h1"]["f"].iloc[0] == 1e-4
    cal = pd.bdate_range("2018-01-02", "2018-04-30")
    Q = pd.DataFrame(dict(date=cal, lam_G10_M=np.where(cal.month == 2, 0.3, 0.1), mu_G10=0.05))
    p = T.parametry(1, Q)
    assert set(p["parametr"]) == {"lam", "mu"} and set(p["variant"]) == {"G10_M", "G10"} and p.loc[(p["variant"] == "G10_M") & (p["mesyac"] == "2018-02"), "param"].iloc[0] == 0.3
    Q["lam_G10_M"] = np.arange(len(Q)) % 2 * 0.1  # параметр меняется внутри месяца — ошибка
    with pytest.raises(ValueError):
        T.parametry(1, Q)


def test_svod_list_k10_dobavlyaetsya_posle_k9_i_povtor_nichego_ne_dublirue(tmp_path):
    assert SV.LISTY_ITOG9[-1] == ("k9", "krug_9", "K12") and SV.LISTY_ITOG10[-1] == ("k10", "krug_10", "K13") and SV.LISTY_ITOG10[:-1] == SV.LISTY_ITOG9
    pop = pd.DataFrame(dict(nomer=[1, 2], krug=1, kartochka="K01", pravilo=["A1", "A2"], gorizont=1, period=["full", "full"], m17=[0.4, 0.37], pometka="x"))
    otk = pd.DataFrame(dict(nomer=[1, 2], krug=1, pravilo=["A1", "A2"], vid="правило", period="full", gorizont=1, nakop_pary_full=[1, 2], nakop_pary_T2019=0, nakop_chisla_full=[1, 2], nakop_chisla_T2019=0))
    pop.to_csv(tmp_path / "POPYTKI.csv", index=False)
    otk.to_csv(tmp_path / "OTKRYTIYA.csv", index=False)
    d = tmp_path / "krug_10"
    d.mkdir()
    sp = pd.DataFrame(dict(nomer=[1, 2, 3], krug=10, kartochka="K13", pravilo=["G10", "G10", "G10_M"], gorizont=[1, 5, 5], period=["full", "full", "T2019"], m17=[0.29, 0.56, 0.34], pometka="p"))
    so = pd.DataFrame(dict(nomer=[1, 2, 3], krug=10, pravilo=sp["pravilo"], vid="основное", period=sp["period"], gorizont=sp["gorizont"], nakop_pary_full=9, nakop_pary_T2019=9, nakop_chisla_full=9, nakop_chisla_T2019=9))
    sp.to_csv(d / "POPYTKI_k10.csv", index=False)
    so.to_csv(d / "OTKRYTIYA_k10.csv", index=False)
    k10 = SV.LISTY_ITOG10[-1:]
    assert SV.svod(tmp_path, k10) == {"k10": "нет файлов"}
    (d / "OTCHET.md").write_text("x", encoding="utf-8")
    assert SV.svod(tmp_path, k10) == {"k10": "добавлен"}
    snimok = ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes())
    assert SV.svod(tmp_path, k10) == {"k10": "уже есть"}
    assert ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes()) == snimok


def test_zapisannye_tablicy_vnutrenne_soglasovany():
    if not (T.OUT_T / "PERIOD_2026.csv").exists():
        pytest.skip("таблицы круга 10 не посчитаны")
    rez, per = pd.read_csv(T.OUT_T / "REZ.csv"), pd.read_csv(T.OUT_T / "PERIOD_2026.csv")
    a = rez[(rez["pravilo"] == "G7p") & (rez["period"] == "full")].set_index("h")["m17"]
    b = per[(per["pul"] == "polnyj") & (per["srez"] == "2017_2025") & (per["ryad"] == "G7p")].set_index("h")["m17"]
    np.testing.assert_allclose(a.sort_index(), b.sort_index(), rtol=1e-12)
    k7 = pd.read_csv(G7.OUT_T / "REZ.csv")
    a7 = k7[(k7["pravilo"] == "G7p") & (k7["period"] == "full")].set_index("h")["m17"]
    np.testing.assert_allclose(a.sort_index(), a7.sort_index(), rtol=1e-9)  # Г7п — то же число, что в круге 7
    p = pd.read_csv(T.OUT_T / "PARAMETRY.csv")
    assert p.loc[p["parametr"] == "lam", "param"].between(0, 1).all() and p.loc[p["parametr"] == "mu", "param"].between(0, 0.9).all()
    n = per[(per["srez"] == "2026_yan_fev") & (per["pul"] == "urezannyj") & (per["ryad"] == "G7p")].set_index("h")["n_strok"]
    assert n.to_dict() == {1: 442, 5: 374, 22: 85}
