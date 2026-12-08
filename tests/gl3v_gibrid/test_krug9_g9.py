"""Круг 9 (Z13, К12): цепочка Г9 = Лп(Г7п) и просмотры Лб, Л+ — состав вариантов на синтетике, ошибки берутся у итогового Г7п (мутация (б): до слоёв выходных сессий — тест различает),
«прогноз на d не меняется при подмене будущего» (синтетика; настоящие ряды: январь 2022 и суббота 13.09.2025 с сессией выходного дня), мутация (а) на уровне цепочки;
правило принятия, порядок Лп → Лб → Л+, контроль, таблицы множителей, шесть чисел и планки, реестры, ряды, свод листа k9."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug7_g7 as G7, krug9_g9 as G, krug9_tabl as T, metr, pravila_l as PL, pravila_p as PP, smes as S, svod_reestrov as SV
from tests.gl3v_gibrid.test_krug5_g5 import sint_df
from tests.gl3v_gibrid.test_krug8_l import oracle
from tests.gl3v_gibrid.test_krug9_lp import oracle_lb

DATY = ("2019-09-13", "2019-11-15")  # поправка на синтетике действует с середины 2019 года (126 известных дат)


@lru_cache(maxsize=None)
def sint9():
    df, cols, _ = sint_df()
    return df, cols


@lru_cache(maxsize=None)
def sint9_r():
    df, cols = sint9()
    return G.schitat_h(1, df, cols)


def lenta(df, f):
    return df[["ticker", "date", "tp", "rv"]].assign(f=f)


# ---- состав вариантов ------------------------------------------------------------------------------------------------------------------------
def test_varianty_sostav_g7p_sovpadaet_s_krugom7_i_mnozhiteli_dejstvuyut():
    df, cols = sint9()
    r = sint9_r()
    F, ex = r["F"], r["ekstra"]
    assert list(F) == ["G7p", "G9", "G9_Lb", "G9_Lplus", "G9_k", "G9_Lb_k", "G9_Lplus_k"] and all(np.isfinite(v).all() and (v > 0).all() for v in F.values())
    np.testing.assert_array_equal(F["G7p"], G7.schitat_h(1, df, cols, list(cols))["F"]["G7_DK_V4"])  # основа — Г7п круга 7 точно
    for k in list(F)[1:]:
        assert np.abs(F[k] / F["G7p"] - 1).max() > 1e-6  # каждый вариант на синтетике не пуст
    rano = (df["date"] < np.sort(df["date"].unique())[126]).to_numpy()
    for k in ("G9", "G9_Lb", "G9_Lplus"):
        np.testing.assert_array_equal(F[k][rano], F["G7p"][rano])  # пока известных дат меньше 126 — множитель 1
        np.testing.assert_array_equal(F[k], F["G7p"] * ex[f"m_{k}"])  # множитель умножает готовый Г7п (последним)
    assert set(ex) >= {"m_G9", "m_G9_Lb", "m_G9_Lplus", "l_s2", "l_sb2", "l_nk"}


def test_mnozhiteli_cepochki_po_oshibkam_itogovogo_g7p_v_lob():
    df, _ = sint9()
    r = sint9_r()
    d = lenta(df, r["F"]["G7p"]).assign(ticker=df["ticker"])
    np.testing.assert_allclose(r["ekstra"]["m_G9"], oracle(d), rtol=1e-10)  # Лп: ошибки ln(rv/f), f — итоговый Г7п
    np.testing.assert_allclose(r["ekstra"]["m_G9_Lb"], oracle_lb(d), rtol=1e-9)
    np.testing.assert_allclose(r["ekstra"]["m_G9_Lplus"], np.maximum(1.0, oracle(d)), rtol=1e-10)


def test_mutaciya_b_oshibki_do_sloev_vyhodnyh_sessij_lovitsya(monkeypatch):
    df, cols = sint9()
    r = sint9_r()
    E = np.exp(np.log(df[list(PP.BAZA)].to_numpy(float)).mean(axis=1))  # ансамбль до слоёв (грубо: геометрическое среднее трёх компонент — другой ряд, чем Г7п)
    ex_vyh = ((df["vyh_d"] == 1) | (df["vyh_tp"] == 1)).to_numpy()
    assert ex_vyh.any() and np.abs(np.log(r["F"]["G7p"] / E)).max() > 1e-3  # Г7п отличается от ряда до слоёв — тест может различать
    d = lenta(df, r["F"]["G7p"])
    base = oracle(d)
    with monkeypatch.context() as mp:
        mp.setattr(G, "oshibki_f", lambda f_itog, E_: E_)  # мутация: ошибки взяты у ансамбля до слоёв
        mut = G.schitat_h(1, df, cols)
    for k in ("G9", "G9_Lb", "G9_Lplus"):
        assert np.abs(mut["ekstra"][f"m_{k}"] - r["ekstra"][f"m_{k}"]).max() > 1e-3  # множитель другой
    assert np.abs(mut["ekstra"]["m_G9"] - base).max() > 1e-3  # и не равен определению «в лоб» по итоговому Г7п
    np.testing.assert_allclose(r["ekstra"]["m_G9"], base, rtol=1e-10)


# ---- утечка -----------------------------------------------------------------------------------------------------------------------------------
def test_utechka_cepochki_sintetika_i_mutaciya_a(monkeypatch):
    df, cols = sint9()
    assert G.utechka(df, cols, DATY, 1) == 0.0  # прогноз всех вариантов на d не меняется при подмене rv (tp > d), признаков и рядов пула (date > d)
    with monkeypatch.context() as mp:  # (а) в оценку входят строки с tp до d + 30 дней
        mp.setattr(S, "chislo_izvestnyh", lambda tp, dd: np.searchsorted(tp, np.asarray(dd) + np.timedelta64(30, "D"), side="right"))
        assert G.utechka(df, cols, DATY, 1) > 1e-9


def test_utechka_lp_lb_lplus_na_sintetike():
    df, _ = sint9()
    x = df[["ticker", "date", "tp", "rv", "vyh_d", "vyh_tp", "div_s_gap_tp", "div_s_g2", *PP.BAZA[:3]]]
    assert G.utechka_lp(x, DATY) == 0.0


def test_utechka_real_dve_daty_yanvar_2022_i_subbota_2025():
    if not (G.G7.PANEL_R7 / "PANEL_R7_full_h22.parquet").exists():
        pytest.skip("нет панелей panel_r7")
    assert G.TOCHKI_UTECHKI == ("2022-01-14", "2025-09-13") and set(G.TOCHKI_UTECHKI) <= set(G.TOCHKI_SLOI) and "2020-03-13" in G.TOCHKI_SLOI
    u = G.utechka_real()
    assert set(u) == {"cepochka_h1_2022", "cepochka_h1_2025", "aktiven_2022", "aktiven_2025", "lp_lb_lplus", "cepochka_h22_2022", "cepochka_h22_2025"}
    assert u["aktiven_2022"] == 1.0 and u["aktiven_2025"] == 1.0  # на проверяемых датах множители Лп и Лб не единица
    assert all(v == 0.0 for k, v in u.items() if not k.startswith("aktiven"))
    p = G7.pan7("full", 1)
    d13 = p[p["date"] == pd.Timestamp("2025-09-13")]
    assert len(d13) > 0 and (d13["vyh_d"] == 1).all() and (d13["vyh_tp"] == 1).all()  # 13.09.2025 — сессия выходного дня


# ---- правило принятия ------------------------------------------------------------------------------------------------------------------------
def rez_df(m17: dict, kontrol: float = 1.01) -> pd.DataFrame:
    """m17: {(вариант, h, срез): число}; Г7п = 1; варианты ниже на full (0,9) и равны на T2019; контроль каждого выше Г7п (1,01)."""
    rows = []
    for v in ("G7p", *T.OSN, *[f"{x}_k" for x in T.OSN]):
        for h in (1, 5, 22):
            for per, base in (("full", 1.0 if v == "G7p" else (kontrol if v.endswith("_k") else 0.9)), ("T2019", 1.0)):
                rows.append(dict(pravilo=v, h=h, period=per, m17=m17.get((v, h, per), base)))
    return pd.DataFrame(rows)


def prin(m17=None, kontrol=1.01):
    r = rez_df(m17 or {}, kontrol)
    return T.prinyatie(r, T.kontrol(r))


def test_prinyatie_izvestnye_otvety_i_prichiny():
    p = prin()
    assert all(p[v]["prinyat"] for v in T.OSN) and T.imya_g9p(p) == "G9"  # приняты все — берётся Лп
    p = prin({("G9_Lb", 22, "T2019"): 1.0 + 1e-6})
    assert not p["G9_Lb"]["prinyat"] and "на т2019 выше Г7п: h22" in p["G9_Lb"]["prichina"] and p["G9_Lb"]["full_nizhe"] and p["G9"]["prinyat"]
    p = prin({("G9_Lplus", 5, "full"): 1.0})
    assert not p["G9_Lplus"]["full_nizhe"] and "на full не ниже Г7п: h5" in p["G9_Lplus"]["prichina"]  # равен Г7п на full — не ниже
    p = prin({("G9", 22, "T2019"): 1.0 + 1e-13})
    assert p["G9"]["prinyat"]  # допуск 1e-12
    p = prin(kontrol=0.95)  # контроль тоже ниже Г7п — выигрыш не исчез
    assert not any(p[v]["prinyat"] for v in T.OSN) and all("контроль дал выигрыш: h1, h5, h22" in p[v]["prichina"] for v in T.OSN) and T.imya_g9p(p) == "G7p"
    p = prin({("G9_k", 5, "full"): 0.99})
    assert not p["G9"]["prinyat"] and not p["G9"]["kontrol_bez_vyigrysha"] and p["G9_Lb"]["prinyat"]  # контроль — по каждому варианту отдельно


def test_imya_g9p_poryadok_lp_lb_lplus():
    pr = lambda *s: {v: dict(prinyat=bool(x)) for v, x in zip(T.OSN, s)}  # noqa: E731
    assert [T.imya_g9p(pr(*s)) for s in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1), (0, 1, 1), (1, 0, 1))] == ["G7p", "G9", "G9_Lb", "G9_Lplus", "G9", "G9_Lb", "G9"]


# ---- множители по месяцам и окнам -----------------------------------------------------------------------------------------------------------
def test_mnozhiteli_tablica_mesyacy_i_okna_v_tom_chisle_2025():
    cal = pd.bdate_range("2020-01-02", "2025-12-31")
    n = len(cal)
    m = np.where((cal >= "2020-02-01") & (cal <= "2020-03-31"), 1.4, np.where(cal.year == 2025, 1.2, 1.0))
    rows = pd.DataFrame(dict(date=np.repeat(cal, 2), ticker=np.tile(["A", "B"], n))).assign(rv=1.0, f_G7p=1.0, l_s2=0.5, l_sb2=0.4)
    for v in T.OSN:
        rows[f"m_{v}"], rows[f"f_{v}"] = np.repeat(m, 2), 2.0  # прогноз 2 при rv 1 — хуже Г7п
    t = T.mnozhiteli(1, rows)
    assert (t["razdel"] == "okno").sum() == 9 and set(t.loc[t["razdel"] == "okno", "metka"]) == {"2022_yan_fev", "2020_fev_mar", "2025_god"}
    x = t[(t["metka"] == "2020_fev_mar") & (t["variant"] == "G9_Lb")].iloc[0]
    assert x["m_sred"] == pytest.approx(1.4) and x["m_min"] == pytest.approx(1.4) and x["n_dat"] == 42 and np.isnan(x["s2_sred"])  # у Лб σ² по бумагам — отдельной колонки нет
    y = t[(t["metka"] == "2025_god") & (t["variant"] == "G9")].iloc[0]
    assert y["m_sred"] == pytest.approx(1.2) and y["n_dat"] == int((cal.year == 2025).sum()) and y["dQ"] < 0 and y["s2_sred"] == pytest.approx(0.5)  # Г7п − Лп < 0 при худшем прогнозе
    assert (t["razdel"] == "mesyac").sum() == 3 * len(pd.Series(cal.strftime("%Y-%m")).unique())


# ---- шесть чисел и планки, реестры, ряды, свод ----------------------------------------------------------------------------------------------
def tmp_rez_znach(tmp_path, m17_full, m17_t19, p2, holm):
    rows, z = [], []
    cel = {("full", 1): 0.292, ("full", 5): 0.469, ("full", 22): 0.678, ("T2019", 1): 0.207, ("T2019", 5): 0.293, ("T2019", 22): 0.310}
    for imya in ("G9", "G9p", "G7p"):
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
    for imya in ("G9", "G9p", "G7p"):
        assert f"{imya}: планка 0 да; 1 да; 2 да (Холм 3: да); 3: 6 из 6" in s
    hi = {1: 0.31, 5: 0.61, 22: 0.71}
    tmp_rez_znach(tmp_path, hi, {h: 0.4 for h in hi}, {1: 0.02, 5: 0.001, 22: 0.001}, {1: 0.06, 5: 0.003, 22: 0.003})
    assert "G9p: планка 0 да; 1 нет; 2 нет (Холм 3: нет); 3: 0 из 6" in T.shest_chisel(tmp_path)


def test_otkrytiya_schet_i_vid_i_urez_pul(tmp_path):
    k1p = pd.DataFrame(dict(nomer=[1, 2], krug=1, kartochka="K01", pravilo=["A1", "G9"], gorizont=1, period=["full", "full"], m17=0.4, pometka="x"))
    k1o = pd.DataFrame(dict(nomer=[1, 2], krug=1, pravilo=["A1", "G9"], vid="правило", period="full", gorizont=1, nakop_pary_full=[1, 2], nakop_pary_T2019=0, nakop_chisla_full=[1, 2], nakop_chisla_T2019=0))
    k1p.to_csv(tmp_path / "POPYTKI.csv", index=False)
    k1o.to_csv(tmp_path / "OTKRYTIYA.csv", index=False)
    rez = pd.DataFrame([dict(pravilo=v, h=h, period=per, m17=0.3) for v in ("G9", "G9_Lb", "G9_k", "G7p", "G9p") for h in (1, 5) for per in ("full", "T2019", "full_bez2022")])
    per = pd.DataFrame(dict(h=[1, 1, 1], pul="urezannyj", srez=["2017_2025", "2026_yan_fev", "2017_2025"], ryad=["G9p", "G9p", "G7p"], m17=0.3))
    pop, otk = T.popytki_otkrytiya(dict(REZ=rez, PERIOD_2026=per), tmp_path, "G9_Lb")
    assert not pop["pravilo"].isin(["G7p", "G9p"]).any()  # Г7п (уже в круге 7) и алиас Г9п — не новые числа
    assert set(pop.loc[pop["pometka"].str.startswith("справочно"), "pravilo"]) == {"G9p_urez_pul"} and len(pop) == 3 * 6 + 2
    assert set(pop.loc[pop["pravilo"] == "G9_k", "pometka"]) == {"контроль (к2): множитель сдвинут на 250 дат"} and set(otk["period"]) == {"full", "T2019"} and (otk["krug"] == 9).all()
    assert dict(zip(otk["pravilo"], otk["vid"])) == {"G9": "основное", "G9_Lb": "просмотр", "G9_k": "контроль", "G9p_urez_pul": "просмотр"}
    assert otk["nakop_pary_full"].iloc[-1] == 2 + 2 + 1 and otk["nakop_pary_T2019"].iloc[-1] == 3  # новые пары full: G9_Lb, G9_k, G9p_urez_pul ((G9, full) уже была); T2019: G9, G9_Lb, G9_k
    pop0, _ = T.popytki_otkrytiya(dict(REZ=rez, PERIOD_2026=per), tmp_path, "G7p")
    assert not pop0["pravilo"].str.endswith("_urez_pul").any()  # Г9п = Г7п: на урезанном пуле новых чисел нет


def test_ryady_g9_i_g9p_stolbcy_loss_i_srezy():
    P = pd.DataFrame(dict(ticker="A", date=pd.to_datetime(["2018-12-28", "2019-03-01", "2019-12-30"]), tp=pd.to_datetime(["2018-12-31", "2019-03-04", "2020-01-09"]), rv=[2e-4, 1e-4, 3e-4],
                          f_G9=[1e-4, 1e-4, 2e-4], f_G9_Lb=[1.5e-4, 1e-4, 2e-4]))
    R = {per: {h: dict(P=P) for h in (1, 5, 22)} for per in ("full", "T2019")}
    ry = T.ryady(R, "G9_Lb")
    assert len(ry) == 12 and list(ry["G9_full_h1"].columns) == ["ticker", "date", "tp", "f", "rv", "loss"]
    assert len(ry["G9_full_h1"]) == 3 and len(ry["G9_T2019_h5"]) == 2 and (ry["G9_T2019_h5"]["date"].dt.year == 2019).all()
    np.testing.assert_allclose(ry["G9_full_h1"]["loss"], metr.qlike(ry["G9_full_h1"]["f"], ry["G9_full_h1"]["rv"]))
    assert ry["G9p_full_h1"]["f"].iloc[0] == 1.5e-4 and ry["G9_full_h1"]["f"].iloc[0] == 1e-4  # Г9п — принятый вариант, Г9 — Лп


def test_ryady_2026_urezannyj_pul_zapisan_s_2017_po_2025():
    P = pd.DataFrame(dict(ticker="A", date=pd.to_datetime(["2025-12-29", "2026-01-12", "2026-02-02"]), tp=pd.to_datetime(["2025-12-30", "2026-01-13", "2026-02-03"]), rv=1e-4, f_G9=1.1e-4, f_G7p=1.2e-4, f_G9_Lb=1.3e-4))
    ry = T.ryady_2026({h: dict(P=P) for h in (1, 5, 22)}, "G9_Lb")
    assert len(ry) == 3 * 5 and len(ry["G9p_Y2026_h1"]) == 2 and len(ry["G9p_pul2026_2017_2025_h22"]) == 1 and "G7p_Y2026_h1" not in ry and len(ry["G7p_pul2026_2017_2025_h5"]) == 1
    assert (ry["G9p_Y2026_h1"]["date"].dt.year == 2026).all() and ry["G9p_pul2026_2017_2025_h1"]["f"].iloc[0] == 1.3e-4 and ry["G9_pul2026_2017_2025_h1"]["f"].iloc[0] == 1.1e-4


def test_svod_list_k9_dobavlyaetsya_posle_k8_i_povtor_nichego_ne_dublirue(tmp_path):
    assert SV.LISTY_ITOG8[-1] == ("k8", "krug_8", "K11") and SV.LISTY_ITOG9[-1] == ("k9", "krug_9", "K12") and SV.LISTY_ITOG9[:-1] == SV.LISTY_ITOG8
    pop = pd.DataFrame(dict(nomer=[1, 2], krug=1, kartochka="K01", pravilo=["A1", "A2"], gorizont=1, period=["full", "full"], m17=[0.4, 0.37], pometka="x"))
    otk = pd.DataFrame(dict(nomer=[1, 2], krug=1, pravilo=["A1", "A2"], vid="правило", period="full", gorizont=1, nakop_pary_full=[1, 2], nakop_pary_T2019=0, nakop_chisla_full=[1, 2], nakop_chisla_T2019=0))
    pop.to_csv(tmp_path / "POPYTKI.csv", index=False)
    otk.to_csv(tmp_path / "OTKRYTIYA.csv", index=False)
    d = tmp_path / "krug_9"
    d.mkdir()
    sp = pd.DataFrame(dict(nomer=[1, 2, 3], krug=9, kartochka="K12", pravilo=["G9", "G9", "G9_Lb"], gorizont=[1, 5, 5], period=["full", "full", "T2019"], m17=[0.29, 0.56, 0.34], pometka="p"))
    so = pd.DataFrame(dict(nomer=[1, 2, 3], krug=9, pravilo=sp["pravilo"], vid="основное", period=sp["period"], gorizont=sp["gorizont"], nakop_pary_full=9, nakop_pary_T2019=9, nakop_chisla_full=9, nakop_chisla_T2019=9))
    sp.to_csv(d / "POPYTKI_k9.csv", index=False)
    so.to_csv(d / "OTKRYTIYA_k9.csv", index=False)
    k9 = SV.LISTY_ITOG9[-1:]
    assert SV.svod(tmp_path, k9) == {"k9": "нет файлов"}
    (d / "OTCHET.md").write_text("x", encoding="utf-8")
    assert SV.svod(tmp_path, k9) == {"k9": "добавлен"}
    snimok = ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes())
    assert SV.svod(tmp_path, k9) == {"k9": "уже есть"}
    assert ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes()) == snimok
    p, o2 = pd.read_csv(tmp_path / "POPYTKI.csv"), pd.read_csv(tmp_path / "OTKRYTIYA.csv")
    assert p["nomer"].tolist() == list(range(1, 6)) and o2["nomer"].tolist() == list(range(1, 6)) and p["kartochka"].tolist()[2:] == ["K12"] * 3
    assert o2[["nakop_pary_full", "nakop_pary_T2019", "nakop_chisla_full", "nakop_chisla_T2019"]].iloc[-1].tolist() == [3, 1, 4, 1]


def test_zapisannye_tablicy_vnutrenne_soglasovany():
    if not (T.OUT_T / "PERIOD_2026.csv").exists():
        pytest.skip("таблицы круга 9 не посчитаны")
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
