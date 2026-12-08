"""Круг 11 (Z16, К14): цепочка Г11 = Г7п с Кр, Рс и Лч — состав вариантов на синтетике, порядок слоёв (ансамбль → Кр → Рс → ДК и В4 → Лч последним), Кр пуст на h1, «прогноз на d не меняется при подмене будущего»
(синтетика; настоящие ряды — окна января 2022 и 13.09.2019, Кр и Рс на всей истории h5 и h22), мутации (б), (в), (г), (е) на уровне цепочки; правило принятия, Г11п, шесть чисел и планки, реестры, ряды, параметры, свод листа k11."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug5_g5 as G5, krug6_g6 as G6, krug7_g7 as G7, krug11_g11 as G, krug11_tabl as T, metr, pravila_ea as EA, pravila_kr as PK, pravila_lch as LCH, pravila_p as PP, pravila_rs as PS, smes as S, svod_reestrov as SV
from tests.gl3v_gibrid.test_krug5_g5 import sint_df

DATY = ("2019-09-13", "2019-11-15")  # на синтетике слои действуют с мая 2019 года (126 известных дат)
KRATKIE = [f"f_h1_{m}" for m in ("harj", "lgbm", "xgb", "xgb_opora")]


@lru_cache(maxsize=None)
def sint11():
    """Синтетика h5: к df круга 5 добавлены HAR-C и ряды `f_h1_*` (видят текущую rv с шумом); режимы по 30 дат — rv выше и компоненты расходятся. Возвращает (df, пул h5, пул с рядами `f_h5_*`, пул h1)."""
    df, cols1, _ = sint_df()
    d, rng = df.copy(), np.random.default_rng(11)
    q = ((pd.factorize(d["date"])[0] // 30) % 2).astype(float)
    d["rv"] = d["rv"] * np.exp(0.5 * q)
    for c in cols1:
        d[c] = d[c] * np.exp(0.25 * q * rng.normal(size=len(d)))
    for c in KRATKIE:
        d[c] = d["rv"] * np.exp(rng.normal(0, 0.15, len(d)))
    d["f_harc"] = d["f_harj"] * np.exp(rng.normal(0, 0.1, len(d)))
    for m in ("harj", "lgbm", "xgb", "xgb_opora"):
        d[f"f_h5_{m}"] = d["rv"] * np.exp(rng.normal(0, 0.3, len(d)))
    cols5 = PP.sostav(5)
    return d, cols5, cols5 + [f"f_h5_{m}" for m in ("harj", "lgbm", "xgb", "xgb_opora")], list(cols1)


@lru_cache(maxsize=None)
def sint11_r():
    d, cols5, _, _ = sint11()
    return G.schitat_h(5, d, cols5)


# ---- состав и порядок слоёв -------------------------------------------------------------------------------------------------------------------
def test_sostav_variantov_i_ekstra():
    r = sint11_r()
    assert list(r["F"]) == list(T.VARIANTY) == ["G7p", "G11_Kr", "G11_Rs", "G11_Lch", "G11_KrRs", "G11_KrLch", "G11_RsLch", "G11", "G11_Kr_k", "G11_Rs_k", "G11_Lch_k"]
    assert all(np.isfinite(v).all() and (v > 0).all() for v in r["F"].values())
    assert set(r["ekstra"]) == {"kappa_G11_Kr", "kappa_G11_KrRs", "kappa_G11_KrLch", "kappa_G11", "gamma_G11_Rs", "gamma_G11_KrRs", "gamma_G11_RsLch", "gamma_G11", "mlch_G11_Lch", "mlch_G11_KrLch", "mlch_G11_RsLch", "mlch_G11"}
    assert r["s_cols"] == KRATKIE and r["cols"] == sint11()[1]
    for k in list(r["F"])[1:]:
        assert np.abs(r["F"][k] / r["F"]["G7p"] - 1).max() > 1e-6  # каждый вариант на синтетике не пуст
    assert r["ekstra"]["kappa_G11"].max() > 0 and r["ekstra"]["gamma_G11"].max() > 0


def test_g7p_sovpadaet_s_g7_i_poryadok_sloev_kr_rs_potom_dk_v4_potom_lch():
    df, cols, _, _ = sint11()
    r = sint11_r()
    c = G6.kontekst(df)
    tid, date, tp, rv = c["a"]
    r0 = EA.pravila(G5.dd_df(df, cols), df, cols, True)
    E, E0 = EA.ansambli(r0, 0, 0)
    np.testing.assert_array_equal(r["F"]["G7p"], G7.cepochka7(E, E0, c, 1, 1)[0])  # Г7п круга 9 — без Кр, Рс, Лч, побитно
    K = PK.sloj_kr(date, tp, rv, tid, E, E0, PK.ln_s(df, cols, 5))
    R = PS.sloj_rs(date, tp, rv, tid, K["E"], K["E0"], PS.s2_ryada(df))  # Рс — на выходе Кр
    f = G7.cepochka7(R["E"], R["E0"], c, 1, 1)[0]  # затем слои выходных сессий и дивидендное слагаемое — на Э*, Э⁰*
    L = LCH.mnozhiteli_lch(date, tp, rv, f, 5)  # Лч — последним, по ошибкам этой цепочки
    np.testing.assert_array_equal(r["F"]["G11"], f * L["m"])
    np.testing.assert_array_equal(r["ekstra"]["kappa_G11"], K["kappa_row"])
    np.testing.assert_array_equal(r["ekstra"]["gamma_G11"], R["gamma_row"])
    np.testing.assert_array_equal(r["ekstra"]["mlch_G11"], L["m"])
    assert np.abs(L["m"] - LCH.mnozhiteli_lch(date, tp, rv, r["F"]["G7p"], 5)["m"]).max() > 1e-6  # ошибки берутся у цепочки с Кр и Рс, не у Г7п
    np.testing.assert_array_equal(r["F"]["G11_Lch"], r["F"]["G7p"] * r["ekstra"]["mlch_G11_Lch"])  # слой отдельно — множитель на Г7п (= Лп круга 9 на h5)


def test_kr_pust_na_h1_i_rs_lch_nezavisimy():
    df, _, _, cols1 = sint11()
    r = G.schitat_h(1, df, cols1)
    assert r["s_cols"] == []
    np.testing.assert_array_equal(r["F"]["G11_Kr"], r["F"]["G7p"])  # на h1 слой пуст
    np.testing.assert_array_equal(r["F"]["G11_KrRs"], r["F"]["G11_Rs"])
    np.testing.assert_array_equal(r["F"]["G11_KrLch"], r["F"]["G11_Lch"])
    np.testing.assert_array_equal(r["F"]["G11"], r["F"]["G11_RsLch"])
    assert (r["ekstra"]["kappa_G11"] == 0).all() and np.abs(r["F"]["G11_Rs"] / r["F"]["G7p"] - 1).max() > 1e-6


def test_kontrol_otlichaetsya_ot_nastoyashchego_sloya():
    r = sint11_r()
    for a, b in (("G11_Kr_k", "G11_Kr"), ("G11_Rs_k", "G11_Rs"), ("G11_Lch_k", "G11_Lch")):
        assert np.abs(r["F"][a] / r["F"][b] - 1).max() > 1e-6 and np.abs(r["F"][a] / r["F"]["G7p"] - 1).max() > 1e-6


def test_mutaciya_e_slagaemoe_g2_ne_smeshivaetsya_so_sloyami(monkeypatch):
    df, cols, _, _ = sint11()
    gap = G6.kontekst(df)["gap"] == 1
    r = sint11_r()
    for mod, imya in ((PK, "G11_Kr"), (PS, "G11_Rs")):
        with monkeypatch.context() as mp:
            mp.setattr(mod, "vhod_sloya", lambda E, E0: E)  # слой применён к ансамблю с g²
            m = G.schitat_h(5, df, cols)
        assert gap.any() and np.abs(m["F"][imya][gap] / r["F"][imya][gap] - 1).max() > 1e-4  # тест ловит мутацию (е) на строках гэпа


def test_mutaciya_g_v_s_ryad_svoego_gorizonta_na_cepochke(monkeypatch):
    df, _, cols_x, _ = sint11()
    base = G.schitat_h(5, df, cols_x)  # в пуле есть `f_h5_*`: на h5 они в S не входят
    assert base["s_cols"] == KRATKIE
    with monkeypatch.context() as mp:
        mp.setattr(PK, "koroche", lambda k, h: k <= h)
        m = G.schitat_h(5, df, cols_x)
    assert len(m["s_cols"]) == 8 and np.abs(m["F"]["G11_Kr"] / base["F"]["G11_Kr"] - 1).max() > 1e-4  # ряд своего горизонта изменил прогноз: тест ловит


def test_mutaciya_v_dvustoronnyaya_podtyazhka_na_cepochke(monkeypatch):
    df, cols, _, _ = sint11()
    r = sint11_r()
    with monkeypatch.context() as mp:
        mp.setattr(PK, "odnostoronnyaya", lambda u: np.asarray(u, float))
        m = G.schitat_h(5, df, cols)
    assert np.abs(m["F"]["G11_Kr"] / r["F"]["G11_Kr"] - 1).max() > 1e-4


# ---- утечка -----------------------------------------------------------------------------------------------------------------------------------
def test_utechka_cepochki_sintetika_dve_daty_i_mutacii_b(monkeypatch):
    df, cols, _, _ = sint11()
    assert G.utechka(df, cols, DATY, 5) == 0.0  # все варианты, κ, γ и множитель Лч на строках ≤ d не меняются при подмене будущего
    with monkeypatch.context() as mp:  # (б) b по всей выборке
        mp.setattr(PK, "b_proshloe", lambda x, dj, T_: np.full(len(x), float(np.mean(x))))
        assert G.utechka(df, cols, DATY, 5) > 1e-9
    with monkeypatch.context() as mp:  # (б) s̄² по всей выборке
        mp.setattr(PS, "s2_proshloe", lambda s2, dj, T_: np.full(len(s2), float(np.mean(s2))))
        assert G.utechka(df, cols, DATY, 5) > 1e-9


def test_utechka_cepochki_mutaciya_a_stroki_tp_posle_d(monkeypatch):
    df, cols, _, _ = sint11()
    with monkeypatch.context() as mp:  # (а) в оценку κ, γ и σ² входят строки с tp до d + 30 дней
        mp.setattr(S, "chislo_izvestnyh", lambda tp, dd: np.searchsorted(tp, np.asarray(dd) + np.timedelta64(30, "D"), side="right"))
        assert G.utechka(df, cols, DATY, 5) > 1e-9


def test_podmena11_menyaet_ln_s_minus_ln_f_i_s2_budushchih_strok():
    df, cols, _, _ = sint11()
    d = np.datetime64(pd.Timestamp(DATY[0]))
    x = G.podmena11(df, cols, d)
    fut, past = (df["date"].to_numpy("datetime64[ns]") > d), (df["date"].to_numpy("datetime64[ns]") <= d)
    assert np.abs(PS.s2_ryada(x)[fut] - PS.s2_ryada(df)[fut]).max() > 1e-3  # s² будущих строк изменился (общий множитель строки её бы не менял)
    assert np.abs((PK.ln_s(x, cols, 5) - np.log(x[PP.BAZA[0]]))[fut] - (PK.ln_s(df, cols, 5) - np.log(df[PP.BAZA[0]]))[fut]).max() > 1e-3
    np.testing.assert_array_equal(x.loc[past, cols].to_numpy(), df.loc[past, cols].to_numpy())  # прошлое не тронуто


def test_utechka_kr_rs_na_vsej_istorii_sintetika():
    df, cols, _, _ = sint11()
    u = G.utechka_kr_rs(df[["ticker", "date", "tp", "rv", "vyh_d", "vyh_tp", "div_s_gap_tp", "div_s_g2", *cols]], cols, 5, DATY)
    assert u["ocenka"] == 0.0 and u["prinud"] == 0.0 and u["aktiven"] == 1.0  # принудительные κ = 0,5, γ = 1 меняют ряд — проверка не вхолостую


def test_utechka_real_dve_daty_yanvar_2022_i_2019():
    if not (G7.PANEL_R7 / "PANEL_R7_full_h22.parquet").exists():
        pytest.skip("нет панелей panel_r7")
    assert G.OKNA_UTECHKI.keys() == {"2022-01-14", "2019-09-13"} and set(G.OKNA_UTECHKI) <= set(G.TOCHKI_SLOI)
    u = G.utechka_real()
    assert set(u) == {f"{k}_h{h}{s}" for h in (5, 22) for k, s in (("kr_rs_ocenka", ""), ("kr_rs_prinud", ""), ("aktiven", ""))} | {f"cepochka_h{h}_{y}" for h in (5, 22) for y in (2022, 2019)}
    assert u["aktiven_h5"] == 1.0 and u["aktiven_h22"] == 1.0 and all(v == 0.0 for k, v in u.items() if not k.startswith("aktiven"))


# ---- правило принятия -------------------------------------------------------------------------------------------------------------------------
def rez_df(m17: dict, kontrol: float = 1.01) -> pd.DataFrame:
    """m17: {(вариант, h, срез): число}; Г7п = 1; слои ниже на full (0,9) и равны на T2019; контроль каждого слоя выше Г7п (1,01)."""
    rows = []
    for v in ("G7p", "G11_Kr", "G11_Rs", "G11_Lch", "G11_Kr_k", "G11_Rs_k", "G11_Lch_k"):
        for h in (1, 5, 22):
            for per, base in (("full", 1.0 if v == "G7p" else (kontrol if v.endswith("_k") else 0.9)), ("T2019", 1.0)):
                rows.append(dict(pravilo=v, h=h, period=per, m17=m17.get((v, h, per), base)))
    return pd.DataFrame(rows)


def prin(m17=None, izm=None, kontrol=1.01):
    r = rez_df(m17 or {}, kontrol)
    return T.prinyatie(r, izm or {(L, h): True for L in T.SLOI for h in (1, 5, 22)}, T.kontrol(r))


def test_prinyatie_izvestnye_otvety():
    p = prin()
    assert all(p[L]["prinyat"] for L in T.SLOI) and T.imya_g11p(p) == "G11"
    p = prin({("G11_Rs", 5, "full"): 1.0})  # равен Г7п — не ниже
    assert not p["Rs"]["prinyat"] and "на full не ниже Г7п: h5" in p["Rs"]["prichina"] and T.imya_g11p(p) == "G11_KrLch"
    p = prin({("G11_Lch", 22, "T2019"): 1.0 + 1e-6})  # как Лп круга 9: т2019 h22 выше на 1e-6
    assert not p["Lch"]["prinyat"] and "на т2019 выше Г7п: h22" in p["Lch"]["prichina"] and T.imya_g11p(p) == "G11_KrRs"
    assert prin({("G11_Lch", 22, "T2019"): 1.0 + 1e-13})["Lch"]["prinyat"]  # допуск 1e-12
    p = prin(kontrol=0.95)  # контроль ниже Г7п — выигрыш не исчез: ни один слой не принят
    assert not any(p[L]["prinyat"] for L in T.SLOI) and "контроль дал выигрыш: h1, h5, h22" in p["Kr"]["prichina"] and T.imya_g11p(p) == "G7p"
    p = prin({("G11_Rs_k", 5, "full"): 0.99})  # контроль — по каждому слою отдельно
    assert not p["Rs"]["prinyat"] and p["Kr"]["prinyat"] and p["Lch"]["prinyat"]


def test_prinyatie_pustoj_sloj_na_gorizonte_i_na_vsex():
    izm = {(L, h): True for L in T.SLOI for h in (1, 5, 22)}
    izm |= {("Kr", 1): False}  # Кр пуст на h1: условия по h1 не проверяются (на h1 Кр «хуже» — не важно)
    p = prin({("G11_Kr", 1, "full"): 5.0, ("G11_Kr", 1, "T2019"): 5.0}, izm)
    assert p["Kr"]["prinyat"] and p["Kr"]["ne_pust_na"] == [5, 22]
    p = prin({("G11_Kr", 5, "full"): 5.0}, izm)
    assert not p["Kr"]["prinyat"]  # на горизонте, где слой не пуст, он выше — не принят
    p = prin(None, {(L, h): (L != "Rs") for L in T.SLOI for h in (1, 5, 22)})
    assert not p["Rs"]["prinyat"] and "слой пуст на всех горизонтах" in p["Rs"]["prichina"] and T.imya_g11p(p) == "G11_KrLch"


def test_imya_g11p_vosem_sostavov():
    pr = lambda *s: {L: dict(prinyat=bool(x)) for L, x in zip(("Kr", "Rs", "Lch"), s)}  # noqa: E731
    assert [T.imya_g11p(pr(*s)) for s in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1))] == ["G7p", "G11_Kr", "G11_Rs", "G11_Lch", "G11_KrRs", "G11_KrLch", "G11_RsLch", "G11"]


def test_izmenil_pustota_sloya_na_full():
    P = {h: pd.DataFrame(dict(f_G7p=[1.0, 2.0], f_G11_Kr=[1.0, 2.0] if h == 1 else [1.1, 2.0], f_G11_Rs=[1.0, 2.0 + 1e-13], f_G11_Lch=[1.0, 2.1])) for h in (1, 5, 22)}
    izm = T.izmenil(P)
    assert izm[("Kr", 1)] is False and izm[("Kr", 5)] is True and izm[("Rs", 1)] is False and izm[("Lch", 5)] is True  # 1e-13 — ниже порога 1e-12


# ---- шесть чисел, реестры, ряды, параметры, свод ---------------------------------------------------------------------------------------------
def tmp_rez_znach(tmp_path, m17_full, m17_t19, p2, holm):
    rows, z = [], []
    cel = {("full", 1): 0.292, ("full", 5): 0.469, ("full", 22): 0.678, ("T2019", 1): 0.207, ("T2019", 5): 0.293, ("T2019", 22): 0.310}
    for imya in ("G11", "G11p", "G7p"):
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
    for imya in ("G11", "G11p", "G7p"):
        assert f"{imya}: планка 0 да; 1 да; 2 да (Холм 3: да); 3: 6 из 6" in s
    hi = {1: 0.31, 5: 0.61, 22: 0.71}
    tmp_rez_znach(tmp_path, hi, {h: 0.4 for h in hi}, {1: 0.02, 5: 0.001, 22: 0.001}, {1: 0.06, 5: 0.003, 22: 0.003})
    assert "G11p: планка 0 да; 1 нет; 2 нет (Холм 3: нет); 3: 0 из 6" in T.shest_chisel(tmp_path)


def test_otkrytiya_schet_i_vid(tmp_path):
    k1p = pd.DataFrame(dict(nomer=[1, 2], krug=1, kartochka="K01", pravilo=["A1", "G11"], gorizont=1, period=["full", "full"], m17=0.4, pometka="x"))
    k1o = pd.DataFrame(dict(nomer=[1, 2], krug=1, pravilo=["A1", "G11"], vid="правило", period="full", gorizont=1, nakop_pary_full=[1, 2], nakop_pary_T2019=0, nakop_chisla_full=[1, 2], nakop_chisla_T2019=0))
    k1p.to_csv(tmp_path / "POPYTKI.csv", index=False)
    k1o.to_csv(tmp_path / "OTKRYTIYA.csv", index=False)
    rez = pd.DataFrame([dict(pravilo=v, h=h, period=per, m17=0.3) for v in ("G11", "G11_Kr", "G11_Rs_k", "G7p", "G11p") for h in (1, 5) for per in ("full", "T2019", "full_bez2022")])
    per = pd.DataFrame(dict(h=[1, 1, 1], pul="urezannyj", srez=["2017_2025", "2026_yan_fev", "2017_2025"], ryad=["G11p", "G11p", "G7p"], m17=0.3))
    pop, otk = T.popytki_otkrytiya(dict(REZ=rez, PERIOD_2026=per), tmp_path, "G11_Lch")
    assert not pop["pravilo"].isin(["G7p", "G11p"]).any() and set(pop["kartochka"]) == {"K14"} and (pop["krug"] == 11).all()
    assert set(pop.loc[pop["pometka"].str.startswith("справочно"), "pravilo"]) == {"G11p_urez_pul"} and len(pop) == 3 * 6 + 2
    assert set(pop.loc[pop["pravilo"] == "G11_Rs_k", "pometka"]) == {T.KONTROLI["G11_Rs_k"]} and set(otk["period"]) == {"full", "T2019"} and (otk["krug"] == 11).all()
    assert dict(zip(otk["pravilo"], otk["vid"])) == {"G11": "основное", "G11_Kr": "просмотр", "G11_Rs_k": "контроль", "G11p_urez_pul": "просмотр"}
    assert otk["nakop_pary_full"].iloc[-1] == 2 + 2 + 1 and otk["nakop_pary_T2019"].iloc[-1] == 3  # новые пары full: G11_Kr, G11_Rs_k, G11p_urez_pul ((G11, full) уже была); T2019: G11, G11_Kr, G11_Rs_k
    pop0, _ = T.popytki_otkrytiya(dict(REZ=rez, PERIOD_2026=per), tmp_path, "G7p")
    assert not pop0["pravilo"].str.endswith("_urez_pul").any()  # Г11п = Г7п: на пуле 2026 года новых чисел нет


def test_ryady_i_parametry():
    P = pd.DataFrame(dict(ticker="A", date=pd.to_datetime(["2018-12-28", "2019-03-01", "2019-12-30"]), tp=pd.to_datetime(["2018-12-31", "2019-03-04", "2020-01-09"]), rv=[2e-4, 1e-4, 3e-4],
                          f_G11=[1e-4, 1e-4, 2e-4], f_G11_Kr=[1.5e-4, 1e-4, 2e-4]))
    R = {per: {h: dict(P=P) for h in (1, 5, 22)} for per in ("full", "T2019")}
    ry = T.ryady(R, "G11_Kr")
    assert len(ry) == 12 and list(ry["G11_full_h1"].columns) == ["ticker", "date", "tp", "f", "rv", "loss"] and len(ry["G11_T2019_h5"]) == 2
    np.testing.assert_allclose(ry["G11_full_h1"]["loss"], metr.qlike(ry["G11_full_h1"]["f"], ry["G11_full_h1"]["rv"]))
    assert ry["G11p_full_h1"]["f"].iloc[0] == 1.5e-4 and ry["G11_full_h1"]["f"].iloc[0] == 1e-4
    cal = pd.bdate_range("2018-01-02", "2018-04-30")
    Q = pd.DataFrame(dict(date=cal, kappa_G11_Kr=np.where(cal.month == 2, 0.3, 0.1), gamma_G11=0.5, mlch_G11_Lch=np.where(cal.month == 2, 1.5, 1.0) + np.arange(len(cal)) * 0.001))
    p = T.parametry(1, Q)
    assert set(p["parametr"]) == {"kappa", "gamma", "mlch"} and set(p["variant"]) == {"G11_Kr", "G11", "G11_Lch"}
    assert p.loc[(p["variant"] == "G11_Kr") & (p["mesyac"] == "2018-02"), "param"].iloc[0] == 0.3
    x = p[(p["variant"] == "G11_Lch") & (p["mesyac"] == "2018-02")].iloc[0]
    assert x["pmin"] < x["param"] < x["pmax"]  # множитель Лч меняется внутри месяца: среднее, минимум, максимум
    Q["kappa_G11_Kr"] = np.arange(len(Q)) % 2 * 0.1  # κ меняется внутри месяца — ошибка
    with pytest.raises(ValueError):
        T.parametry(1, Q)


def test_svod_list_k11_dobavlyaetsya_posle_k10_i_povtor_nichego_ne_dublirue(tmp_path):
    assert SV.LISTY_ITOG10[-1] == ("k10", "krug_10", "K13") and SV.LISTY_ITOG11[-1] == ("k11", "krug_11", "K14") and SV.LISTY_ITOG11[:-1] == SV.LISTY_ITOG10
    pop = pd.DataFrame(dict(nomer=[1, 2], krug=1, kartochka="K01", pravilo=["A1", "A2"], gorizont=1, period=["full", "full"], m17=[0.4, 0.37], pometka="x"))
    otk = pd.DataFrame(dict(nomer=[1, 2], krug=1, pravilo=["A1", "A2"], vid="правило", period="full", gorizont=1, nakop_pary_full=[1, 2], nakop_pary_T2019=0, nakop_chisla_full=[1, 2], nakop_chisla_T2019=0))
    pop.to_csv(tmp_path / "POPYTKI.csv", index=False)
    otk.to_csv(tmp_path / "OTKRYTIYA.csv", index=False)
    d = tmp_path / "krug_11"
    d.mkdir()
    sp = pd.DataFrame(dict(nomer=[1, 2, 3], krug=11, kartochka="K14", pravilo=["G11", "G11", "G11_Kr"], gorizont=[1, 5, 5], period=["full", "full", "T2019"], m17=[0.29, 0.56, 0.34], pometka="p"))
    so = pd.DataFrame(dict(nomer=[1, 2, 3], krug=11, pravilo=sp["pravilo"], vid="основное", period=sp["period"], gorizont=sp["gorizont"], nakop_pary_full=9, nakop_pary_T2019=9, nakop_chisla_full=9, nakop_chisla_T2019=9))
    sp.to_csv(d / "POPYTKI_k11.csv", index=False)
    so.to_csv(d / "OTKRYTIYA_k11.csv", index=False)
    k11 = SV.LISTY_ITOG11[-1:]
    assert SV.svod(tmp_path, k11) == {"k11": "нет файлов"}
    (d / "OTCHET.md").write_text("x", encoding="utf-8")
    assert SV.svod(tmp_path, k11) == {"k11": "добавлен"}
    snimok = ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes())
    assert SV.svod(tmp_path, k11) == {"k11": "уже есть"}
    assert ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes()) == snimok


def test_zapisannye_tablicy_vnutrenne_soglasovany():
    if not (T.OUT_T / "PERIOD_2026.csv").exists():
        pytest.skip("таблицы круга 11 не посчитаны")
    rez, per = pd.read_csv(T.OUT_T / "REZ.csv"), pd.read_csv(T.OUT_T / "PERIOD_2026.csv")
    a = rez[(rez["pravilo"] == "G7p") & (rez["period"] == "full")].set_index("h")["m17"]
    b = per[(per["pul"] == "polnyj") & (per["srez"] == "2017_2025") & (per["ryad"] == "G7p")].set_index("h")["m17"]
    np.testing.assert_allclose(a.sort_index(), b.sort_index(), rtol=1e-12)
    k7 = pd.read_csv(G7.OUT_T / "REZ.csv")
    a7 = k7[(k7["pravilo"] == "G7p") & (k7["period"] == "full")].set_index("h")["m17"]
    np.testing.assert_allclose(a.sort_index(), a7.sort_index(), rtol=1e-9)  # Г7п — то же число, что в круге 7
    k9 = pd.read_csv(G.G9.OUT_T / "REZ.csv")
    for per_ in ("full", "T2019"):
        for h in (1, 5):  # Лч на h1 и h5 — то же число, что Лп круга 9
            x = rez[(rez["pravilo"] == "G11_Lch") & (rez["h"] == h) & (rez["period"] == per_)]["m17"].iloc[0]
            y = k9[(k9["pravilo"] == "G9") & (k9["h"] == h) & (k9["period"] == per_)]["m17"].iloc[0]
            assert abs(x - y) < 1e-9
    p = pd.read_csv(T.OUT_T / "PARAMETRY.csv")
    assert p.loc[p["parametr"] == "kappa", "param"].between(0, 1).all() and p.loc[p["parametr"] == "gamma", "param"].between(0, 3).all() and (p.loc[p["parametr"] == "mlch", "param"] > 0).all()
    n = per[(per["srez"] == "2026_yan_fev") & (per["pul"] == "urezannyj") & (per["ryad"] == "G7p")].set_index("h")["n_strok"]
    assert n.to_dict() == {1: 442, 5: 374, 22: 85}
