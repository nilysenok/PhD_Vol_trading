"""Круг 20, части Б–Г (Z46, К23): записанные таблицы, ряды и отчёт (читаются из файлов прогона): шесть чисел Г19д круга 19, решение о принятии пересчитывается по записанному REZ_BVG и совпадает с записанным в SLOI_BVG, Г20 = Г19д побитно, если ничего не принято,
приращения SLOI_BVG = разности REZ_BVG, даты — текстом ГГГГ-ММ-ДД, счёт ячеек и меток по годам складывается в итог, блок чисел отчёта равен пересборке из таблиц, строки не шире 60 знаков, реестры."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug20_bvg_tabl as T, puti

OUT = T.OUT_T
DAT = puti.REPO / "data/regen/gl3v_gibrid/krug_20/bvg"
HS = (1, 5, 22)
rd = lambda n: pd.read_csv(OUT / f"{n}_BVG.csv")


def test_g19d_shest_chisel_kruga_19_vtoroj():
    r = rd("REZ")
    g = lambda per: [float(r[(r["pravilo"] == "G19d") & (r["h"] == h) & (r["period"] == per)]["m17"].iloc[0]) for h in HS]
    np.testing.assert_allclose(g("full"), [0.291950, 0.562499, 0.736664], atol=5e-7)
    np.testing.assert_allclose(g("T2019"), [0.225328, 0.332797, 0.395381], atol=5e-7)


def test_reshenie_o_prinyatii_pereschityvaetsya_po_zapisannomu_rez_i_sovpadaet_s_sloi():
    r, s = rd("REZ"), rd("SLOI")
    izm = {(l, h): s[(s["ryad"] == T.IMYA[l]) & (s["h"] == h) & (s["period"] == "full")].iloc[0]["pust_na_gorizonte"] == "нет" for l in T.SLOI for h in HS}
    prin = []
    for l in T.SLOI:
        p = T.prinyatie_sloya(r, izm, l)
        z = s[(s["ryad"] == T.IMYA[l]) & (s["h"] == 1) & (s["period"] == "full")].iloc[0]
        assert ("принят" if p["prinyat"] else "не принят") == z["prinyat"] and p["prichina"] == z["prichina"]
        assert (s[s["ryad"] == T.IMYA[l]]["prinyat"] == z["prinyat"]).all()
        prin += [l] if p["prinyat"] else []
    g20 = s[s["ryad"] == "G20"]["prichina"].iloc[0]
    assert (g20 == "Г20 = Г19д (ни один слой не принят)") == (not prin)


def test_g20_ravno_g19d_pobitno_esli_nichego_ne_prinyato_i_inache_ravno_vybrannomu():
    s = rd("SLOI")
    prin = [l for l in T.SLOI if s[s["ryad"] == T.IMYA[l]].iloc[0]["prinyat"] == "принят"]
    for per in ("full", "T2019", "Y2026", "pul2026_2017_2025"):
        for h in HS:
            a, b = pd.read_parquet(DAT / f"G20_{per}_h{h}.parquet"), pd.read_parquet(DAT / f"G19d_{per}_h{h}.parquet")
            assert len(a) == len(b) and (a[["ticker", "date", "tp"]].to_numpy() == b[["ticker", "date", "tp"]].to_numpy()).all()
            if not prin:
                np.testing.assert_array_equal(a["f"].to_numpy(), b["f"].to_numpy())
            elif len(prin) == 1:  # принят один слой — Г20 побитно равен его ряду
                np.testing.assert_array_equal(a["f"].to_numpy(), pd.read_parquet(DAT / f"{T.IMYA[prin[0]]}_{per}_h{h}.parquet")["f"].to_numpy())


def test_ryady_96_failov_f_rv_loss_polozhitelnye_i_stroki_2026_tolko_do_03_02():
    f = sorted(DAT.glob("*.parquet"))
    assert len(f) == 8 * 4 * 3
    for p in f:
        d = pd.read_parquet(p)
        assert list(d.columns) == ["ticker", "date", "tp", "f", "rv", "loss"] and (d["f"] > 0).all() and (d["rv"] > 0).all() and d["loss"].notna().all()
    y = pd.read_parquet(DAT / "G19d_Y2026_h1.parquet")
    assert y["date"].min() >= pd.Timestamp("2026-01-05") and y["date"].max() <= pd.Timestamp("2026-02-03")
    assert pd.read_parquet(DAT / "G19d_full_h22.parquet")["date"].max() <= pd.Timestamp("2025-12-30")


def test_prirashcheniya_sloi_ravny_raznostyam_rez():
    r, s = rd("REZ"), rd("SLOI")
    for x in s.itertuples():
        a = r[(r["pravilo"] == x.ryad) & (r["h"] == x.h) & (r["period"] == x.period)]["m17"].iloc[0]
        b = r[(r["pravilo"] == "G19d") & (r["h"] == x.h) & (r["period"] == x.period)]["m17"].iloc[0]
        assert x.prirashchenie == pytest.approx(a - b, abs=1e-15) and x.m17 == pytest.approx(a, abs=1e-15)


def test_yachejki_itog_ravny_summe_po_godam_a_metki_sg2_sovpadayut_s_otchetom_chasti_a():
    ya = rd("YACHEJKI")
    for l in ("Цб", "Эк"):
        for h in HS:
            g = ya[(ya["sloj"] == l) & (ya["h"] == h)]
            assert g[g["god"] == 0]["n_yachejki"].iloc[0] == g[(g["god"] >= 2017) & (g["god"] <= 2025)]["n_yachejki"].sum() > 0
            assert (g[g["n_yachejki"] > 0]["mnozhitel_posl"] > 0).all() and g[g["n_yachejki"] == 0]["mnozhitel_posl"].isna().all()
    a = pd.read_csv(OUT / "METKI_A.csv")
    for h in HS:  # метка и попадания Сг2 — те же, что у Сг части А (определение метки не менялось); слагаемое > 0 — на строках, где g² источника ненулевое
        g, k = ya[(ya["sloj"] == "Сг2") & (ya["h"] == h) & (ya["god"] == 0)].iloc[0], a[(a["h"] == h) & (a["god"] == 0)].iloc[0]
        assert (g["n_metka"], g["n_popadanij"], g["n_kontrol"]) == (k["n_metka"], k["n_popadanij"], k["n_metka_kontrol"]) and g["n_term_pos"] >= k["n_metka_term_pos"]
    h22 = ya[(ya["sloj"] == "Сг2") & (ya["h"] == 22) & (ya["god"] == 0)].iloc[0]
    assert h22["n_term_pos"] > 100 * a[(a["h"] == 22) & (a["god"] == 0)].iloc[0]["n_metka_term_pos"]  # g² из строки h1 снимает почти нулевое слагаемое h22 части А (28 из 3082)


def test_stroki_sg2_po_15_i_daty_tekstom_gggg_mm_dd():
    s = rd("STROKI")
    assert s.groupby(["h", "vid"]).size().max() <= 15 and set(s["vid"]) == {"vyigrysh", "proigrysh"}
    for c in ("date", "tp", "gap_proshlyj"):
        assert s[c].astype(str).str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
    assert (s[s["vid"] == "vyigrysh"]["delta_poteri"] < 0).all() and (s[s["vid"] == "proigrysh"]["delta_poteri"] > 0).all()
    assert (pd.to_datetime(s["date"]) < pd.to_datetime(s["tp"])).all() and (pd.to_datetime(s["gap_proshlyj"]) < pd.to_datetime(s["date"])).all()  # прошлогодний гэп состоялся до d


def test_znach_holm_3_i_9_i_pary_sloj_protiv_g19d():
    z = rd("ZNACH")
    assert {"G19d", *T.IMYA.values(), "G20", *[f"{x}_vs_G19d" for x in T.IMYA.values()]} <= set(z["pravilo"])
    for c in ("p2", "p2_hln", "p2_holm3", "p2_holm9"):
        assert z[c].dropna().between(0, 1).all()
    assert z[z["period"] == "full"]["p2_holm3"].notna().all() and z[z["period"] != "full"]["p2_holm3"].isna().all()  # Холм 3 — только три горизонта full
    assert (z["p2_holm9"] >= z["p2"] - 1e-15).all()
    assert set(z["period"]) == {"full", "full_bez2022", "T2019"} and (z[z["period"] == "full"].groupby("pravilo").size() == 3).all()


def test_blok_chisel_otcheta_ravno_peresborke_iz_tablic_i_stroki_ne_shire_60_znakov():
    t = (OUT / T.OTCHET).read_text()
    a, b = t.index(T.METKA_OT) + len(T.METKA_OT), t.index(T.METKA_DO)
    blok = t[a:b].strip().removeprefix("```").removesuffix("```").strip("\n")
    assert blok == T.blok(OUT)
    assert max(len(x) for x in blok.split("\n")) <= T.SHIRINA
    assert t.count("<!--") == 2


def test_reestry_lista_stroki_rez_na_full_i_t2019_i_nakopitelnyj_schet_ne_ubyvaet():
    p, o = pd.read_csv(OUT / "POPYTKI_k20bvg.csv"), pd.read_csv(OUT / "OTKRYTIYA_k20bvg.csv")
    assert set(p["kartochka"]) == {T.KARTOCHKA} and p["nomer"].tolist() == list(range(1, len(p) + 1)) and set(p["krug"]) == {20}
    r = rd("REZ")
    for x in p[p["period"].isin(["full", "T2019"]) & ~p["pravilo"].str.endswith("_urez_pul")].itertuples():
        assert x.m17 == pytest.approx(r[(r["pravilo"] == x.pravilo) & (r["h"] == x.gorizont) & (r["period"] == x.period)]["m17"].iloc[0], abs=1e-15)
    assert len(o) == len(p[p["period"].isin(["full", "T2019"])]) and (o[["nakop_chisla_full", "nakop_chisla_T2019"]].diff().dropna() >= 0).all().all()
    assert all(re.fullmatch(r"G20b_(cb|ek|sg2)(_k)?(_urez_pul)?|G20(_urez_pul)?", x) for x in p["pravilo"])
