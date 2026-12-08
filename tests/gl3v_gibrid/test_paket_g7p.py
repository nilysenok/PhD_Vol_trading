"""Пакет Z14: цепочка Г7п и второй период. Известные ответы на синтетике (слои без одного, множители, ряд на урезанном пуле), сходимость второго периода с `krug_7/PERIOD_2026.csv` на настоящих рядах
и мутация «склейка полного пула со строками 2026 выдана за число периода» (тест обязан различать два числа). Настоящие ряды — только если есть в копии."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug7_g7 as G, paket as PK, paket_dannye as PD, paket_g7p as P7, paket_tabl as PT, paket_vesa as PV, paket_vklad as PVK, pravila_dv as DV
from tests.gl3v_gibrid.test_krug5_g5 import sint_df
from tests.gl3v_gibrid.test_paket import panel17

REPO = Path(__file__).resolve().parents[2]
KRUG7, PANEL_R7 = REPO / "data/regen/gl3v_gibrid/krug_7", REPO / "data/regen/gl3v_gibrid/panel_r7"
PAKET7, REF = REPO / "data/regen/gl3v_gibrid/paket/G7p", REPO / "docs/plany/gibrid/krug_7/PERIOD_2026.csv"
est_krug7 = (KRUG7 / "G7p_full_h1.parquet").exists() and (PANEL_R7 / "PANEL_R7_Y2026_h1.parquet").exists() and REF.exists()


@lru_cache(maxsize=None)
def sint():
    df, cols, _ = sint_df()
    f, r, c, ek = P7.cepochka(df, cols)
    return df, cols, f, r, c, ek, P7.varianty_sloev(df, cols, r, c, ek)


# ---- цепочка Г7п и слои без одного -----------------------------------------------------------------------------------------------------------
def test_cepochka_g7p_ravna_krug7_dk_v4():
    """Цепочка пакета — та же `G7_DK_V4` круга 7 (логика не скопирована): ряды совпадают до 1e-12."""
    df, cols, f, *_ = sint()
    np.testing.assert_allclose(f, G.schitat_h(1, df, cols, cols)["F"]["G7_DK_V4"], rtol=1e-12)


def test_sloi_bez_v4_na_synthetike_bez_rabochih_subbot_ravno_v2_i_formuly_dv():
    df, cols, f, r, c, ek, sl = sint()
    assert (ek["v_a"] == 1.0).all()  # рабочих суббот в ленте нет: априор = 1, В4 = В2 точно
    np.testing.assert_allclose(sl["В4 → В2"], f, rtol=1e-12)
    dvm = DV.maska(c["gap"], c["yach"])
    assert dvm.any() and (c["gap"] == 1).sum() > dvm.sum()  # есть и строки ДВ, и строки гэпа вне ячеек выходных
    np.testing.assert_allclose(sl["ДВ (g² на строках ДВ)"][dvm], (ek["v_m"] * r["Eplus"])[dvm], rtol=1e-12)  # на строках ДВ — m·Э без g²
    np.testing.assert_allclose(sl["ДВ (g² на строках ДВ)"][~dvm], f[~dvm], rtol=1e-12)
    assert not np.allclose(sl["ДВ (g² на строках ДВ)"][dvm], f[dvm], rtol=1e-6)


def test_sloj_bez_mnozhitelya_na_strokah_bez_gepa_ravno_eplus_a_d_ubiraet_g2():
    df, cols, f, r, c, ek, sl = sint()
    ng = c["gap"] != 1
    np.testing.assert_allclose(sl["В2 и В4 (множитель выходных)"][ng], np.asarray(r["Eplus"])[ng], rtol=1e-12)  # m ≡ 1, гэпа нет: прогноз = Э+
    assert not np.allclose(sl["Д"][c["gap"] == 1], f[c["gap"] == 1], rtol=1e-6)  # без Д прогноз на строках гэпа другой
    assert all(np.isfinite(v).all() and (v > 0).all() for v in sl.values())


def test_mutaciya_bez_dv_ostavlyaet_dv_lovitsya_g7p():
    df, cols, f, r, c, ek, sl = sint()
    dvm = DV.maska(c["gap"], c["yach"])
    assert not np.allclose(f[dvm], sl["ДВ (g² на строках ДВ)"][dvm], rtol=1e-6)  # «без ДВ» с включённым ДВ — это сама цепочка; тест это различает


def test_mnozhiteli_v4_mesyacy_izvestnyj_otvet_i_dk_c_v_tablice():
    t = PV.mnozhiteli_v4_mesyacy(pd.to_datetime(["2025-03-03", "2025-03-04", "2025-03-05", "2025-04-01"]), [1, 1, 0, 2], dict(m_v4=[2.0, 4.0, 9.0, 5.0], apriori_v4=[1.0, 1.0, 1.0, 1.5]))
    x = t.set_index(["klyuch", "imya", "komponenta"])
    assert x.loc[("2025-03", "(1,0) дата — выходная", "m_v4"), "znachenie"] == pytest.approx(3.0) and x.loc[("2025-03", "(1,0) дата — выходная", "m_v4"), "n"] == 2
    assert len(t) == 4 and ("2025-03", "(0,0)") not in {(k, i) for k, i, _ in x.index}  # ячейка (0,0) не входит
    df, cols, f, r, c, ek, sl = sint()
    m = P7.mnozhiteli(df, c, r, ek)
    assert (m["imya"] == "ДК: коэффициент c").any() and set(m[m["imya"] == "ДК: коэффициент c"]["komponenta"]) == {"c (после стягивания)", "ĉ (оценка до стягивания)"}


def test_vklad_tablica_sreza_vtorogo_perioda():
    baza = {("Y2026", 1): dict(m17={"full2026": 1.0, "2026_yan_fev": 2.0}, sloi={"Д": {"full2026": 1.5, "2026_yan_fev": 1.9}})}
    komp = [dict(per="Y2026", h=1, imya="f_xgb", m17={"full2026": 1.2, "2026_yan_fev": 2.0})]
    t = PVK.vklad_tablica(baza, komp).set_index(["period", "imya"])
    assert t.loc[("full2026", "f_xgb"), "prirashchenie"] == pytest.approx(0.2) and t.loc[("full2026", "f_xgb"), "vyvod"] == "нужен" and t.loc[("2026_yan_fev", "Д"), "vyvod"] == "мешает"
    assert t.loc[("full2026", "Д"), "m17_cepochki"] == 1.0


# ---- второй период: число периода и склейка -------------------------------------------------------------------------------------------------
def qlike_m17(P: pd.DataFrame, col: str) -> float:
    """Независимый М17 (без `gibrid.metr`): среднее по бумагам среднего QLIKE = r − ln r − 1, r = rv / f."""
    r = P["rv"] / P[col]
    return float((r - np.log(r) - 1).groupby(P["ticker"]).mean().mean())


def sreza_vtorogo_perioda():
    """17 бумаг, 2025 – 03.02.2026: гибрид на урезанном пуле (`f_u`) и склейка (полный пул до 2025 года включительно ×1,3, с 2026 — тот же ряд, что на урезанном пуле)."""
    P = panel17(pd.bdate_range("2025-01-02", "2026-02-03"), {"f_harj": 0.8, "f_xgb": 0.5, "f_lgbm": 0.4, "f_u": 0.2}, seed=3)
    glue = np.where(P["date"].dt.year == 2026, P["f_u"], 1.3 * P["f_u"])
    D = {}
    for h in PD.GOR:
        D[("full", h)] = P[P["date"].dt.year <= 2025].assign(f_gib=glue[(P["date"].dt.year <= 2025).to_numpy()])
        D[("T2019", h)] = P.assign(date=P["date"] - pd.DateOffset(years=6), tp=P["tp"] - pd.DateOffset(years=6), f_gib=P["f_u"])
        D[("Y2026", h)] = P[P["date"].dt.year == 2026].assign(f_gib=P["f_u"][P["date"].dt.year == 2026])
        D[("full2026", h)], D[("full2026s", h)] = P.assign(f_gib=P["f_u"]), P.assign(f_gib=glue)
    return D, P, glue


def ryad_m17(t: pd.DataFrame, pul: str, srez: str, h: int = 1) -> float:
    return float(t[(t["h"] == h) & (t["pul"] == pul) & (t["srez"] == srez) & (t["ryad"] == "gibrid")]["m17"].iloc[0])


def test_period_2026_chislo_perioda_i_sklejka_raznye_chisla_izvestnyj_otvet():
    D, P, glue = sreza_vtorogo_perioda()
    t = PT.period_2026(D)
    assert ryad_m17(t, "urezannyj", "2017_2026") == pytest.approx(qlike_m17(P.assign(f=P["f_u"]), "f"), rel=1e-12)  # число периода: урезанный пул на всей ленте
    assert ryad_m17(t, "sklejka", "2017_2026") == pytest.approx(qlike_m17(P.assign(f=glue), "f"), rel=1e-12)
    assert abs(ryad_m17(t, "urezannyj", "2017_2026") - ryad_m17(t, "sklejka", "2017_2026")) > 1e-3  # два числа различимы
    s26 = P[P["date"].dt.year == 2026]
    assert ryad_m17(t, "urezannyj", "2026_yan_fev") == pytest.approx(qlike_m17(s26.assign(f=s26["f_u"]), "f"), rel=1e-12)  # строки 2026 года — одни и те же в обоих рядах
    assert "не число периода" in PT.podpis(D, "full2026s") and "число периода" in PT.podpis(D, "full2026") and "не число" not in PT.podpis(D, "full2026")
    g = PT.po_godam(D)
    a, b = (g[(g["period"] == p) & (g["h"] == 1) & (g["god"] == "итого")].iloc[0] for p in ("full2026", "full2026s"))
    assert a["m17_gibrid"] != b["m17_gibrid"] and a["podpis"] != b["podpis"]


def test_mutaciya_sklejka_vydana_za_chislo_perioda_lovitsya():
    """Подмена `full2026` склейкой (число периода = склейка полного пула со строками 2026) не проходит сверку с кругом: расхождение ≫ допуска; честная таблица проходит с нулём."""
    D, P, glue = sreza_vtorogo_perioda()
    t = PT.period_2026(D)
    ref = t[t["pul"] != "sklejka"].assign(ryad=lambda x: x["ryad"].replace({"gibrid": "G7p"}))
    assert max(x[1] for x in PK.sverka_period(t, ref)) == 0.0
    D_mut = {k: (D[("full2026s", k[1])] if k[0] == "full2026" else v) for k, v in D.items()}
    bad = max(x[1] for x in PK.sverka_period(PT.period_2026(D_mut), ref))
    assert bad > 1e-3 and bad > PK.TOL
    lost = ref[ref["ryad"] == "G7p"].iloc[1:].assign(h=7)  # строка круга, которой нет в пакете, — расхождение, а не пропуск
    assert max(x[1] for x in PK.sverka_period(t, pd.concat([ref, lost]))) == float("inf")


def test_vse_sreza_urez_zamenyaet_f_gib_a_sklejka_ostayotsya_otdelno_i_otkaz_na_chuzhom_rv(tmp_path):
    D, P, glue = sreza_vtorogo_perioda()
    U = P[["ticker", "date", "tp", "rv"]].assign(f=P["f_u"].to_numpy())
    U["loss"] = PD.metr.qlike(U["f"], U["rv"])
    x = PD.prisvoit_urez(D[("full2026s", 1)], U)
    np.testing.assert_allclose(x["f_gib"], P["f_u"].to_numpy(), rtol=1e-12)
    assert not np.allclose(D[("full2026s", 1)]["f_gib"], x["f_gib"])  # склейка не изменилась
    with pytest.raises(ValueError):
        PD.prisvoit_urez(D[("full2026s", 1)], U.assign(rv=U["rv"] * 1.5))  # rv ряда ≠ rv панели
    with pytest.raises(ValueError):
        PD.prisvoit_urez(D[("full2026s", 1)], U.iloc[10:])  # строк не хватает


def test_fajl_paneli_ishchet_panel_r_i_panel_r7(tmp_path):
    (tmp_path / "PANEL_R7_Y2026_h1.parquet").write_bytes(b"")
    assert PD.fajl_paneli(tmp_path, "Y2026", 1).name == "PANEL_R7_Y2026_h1.parquet"
    with pytest.raises(FileNotFoundError):
        PD.fajl_paneli(tmp_path, "full", 1)


def test_poparno_bez_ryada_gibrida_pomechaetsya_a_ne_padaet():
    D, P, _ = sreza_vtorogo_perioda()
    rows = PT.PM.poparno(D[("full2026", 1)].assign(f_gib=np.nan), 1, "full2026", {"HAR-J": "f_harj"})
    assert rows[0]["pometka"] == PT.JDET


# ---- настоящие ряды (если есть в копии) -----------------------------------------------------------------------------------------------------
@pytest.mark.skipif(not est_krug7, reason="нет рядов круга 7 в копии")
def test_cepochka_urezannogo_pula_h1_sovpadaet_s_period_2026_kruga_7():
    """Пересчёт Г7п на ленте full + 2026 (пул 2026 года) воспроизводит `krug_7/PERIOD_2026.csv` (G7p, urezannyj) на h1: 2017–2026 и 05.01–03.02.2026 до 1e-9; 2017–2025 — тоже."""
    b = PVK.zadacha_baza(("baza", "G7p", "Y2026", 1))
    ref = pd.read_csv(REF)
    ref = ref[(ref["h"] == 1) & (ref["pul"] == "urezannyj") & (ref["ryad"] == "G7p")].set_index("srez")["m17"]
    assert b["m17"]["full2026"] == pytest.approx(ref["2017_2026"], abs=1e-9) and b["m17"]["2026_yan_fev"] == pytest.approx(ref["2026_yan_fev"], abs=1e-9)
    u = PVK.urez_ryady({("Y2026", 1): b})[1]
    assert qlike_m17(u[u["date"].dt.year <= 2025], "f") == pytest.approx(ref["2017_2025"], abs=1e-9)  # независимый счёт М17 2017–2025 на урезанном пуле — число круга
    assert u["date"].max() <= pd.Timestamp("2026-02-27") and u["tp"].max() <= pd.Timestamp("2026-02-27")


@pytest.mark.skipif(not (est_krug7 and (PAKET7 / "UREZ_G7p_h22.parquet").exists()), reason="нет записанного пакета G7p в копии")
def test_period_2026_na_nastoyashchih_ryadah_sovpadaet_s_krugom_7_i_sklejka_otlichna():
    urez = {h: pd.read_parquet(PAKET7 / f"UREZ_G7p_h{h}.parquet") for h in PD.GOR}
    D = PD.vse_sreza(KRUG7, "G7p", KRUG7, PANEL_R7, urez)
    t = PT.period_2026(D)
    assert max(x[1] for x in PK.sverka_period(t, pd.read_csv(REF))) < PK.TOL
    for h in PD.GOR:
        assert abs(ryad_m17(t, "urezannyj", "2017_2026", h) - ryad_m17(t, "sklejka", "2017_2026", h)) > 1e-5  # два числа периода различимы
    D_mut = {k: (D[("full2026s", k[1])] if k[0] == "full2026" else v) for k, v in D.items()}
    assert max(x[1] for x in PK.sverka_period(PT.period_2026(D_mut), pd.read_csv(REF))) > 1e-5
