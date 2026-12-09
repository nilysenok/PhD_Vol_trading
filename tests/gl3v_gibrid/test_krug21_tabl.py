"""Круг 21 (Z48, К24): записанные таблицы, ряды и отчёт (читаются из файлов прогона): шесть чисел Г19д круга 19, решение о принятии пересчитывается по записанному REZ и совпадает с записанным в SLOI, Г21 = Г19д побитно, если ничего не принято (иначе — выбранный ряд),
приращения SLOI = разности REZ, даты — текстом ГГГГ-ММ-ДД, широта по годам складывается в итог и согласована с перечнями дат, блок чисел отчёта равен пересборке из таблиц, строки не шире 60 знаков, реестры."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug21_blok as B, krug21_tabl as T

OUT, DAT = T.OUT_T, T.OUT_D
HS = (1, 5, 22)
rd = lambda n: pd.read_csv(OUT / f"{n}.csv")
DATA = r"\d{4}-\d{2}-\d{2}"


def prinyato() -> list:
    s = rd("SLOI")
    return [l for l in T.SLOI if s[s["ryad"] == T.IMYA[l]].iloc[0]["prinyat"] == "принят"]


def test_g19d_shest_chisel_kruga_19_vtoroj():
    r = rd("REZ")
    g = lambda per: [float(r[(r["pravilo"] == "G19d") & (r["h"] == h) & (r["period"] == per)]["m17"].iloc[0]) for h in HS]
    np.testing.assert_allclose(g("full"), [0.291950, 0.562499, 0.736664], atol=5e-7)
    np.testing.assert_allclose(g("T2019"), [0.225328, 0.332797, 0.395381], atol=5e-7)


def test_reshenie_o_prinyatii_pereschityvaetsya_po_zapisannomu_rez_i_sovpadaet_s_sloi():
    r, s = rd("REZ"), rd("SLOI")
    izm = {(l, h): s[(s["ryad"] == T.IMYA[l]) & (s["h"] == h) & (s["period"] == "full")].iloc[0]["pust_na_gorizonte"] == "нет" for l in T.SLOI for h in HS}
    for l in T.SLOI:
        p = T.prinyatie_sloya(r, izm, l)
        z = s[(s["ryad"] == T.IMYA[l]) & (s["h"] == 1) & (s["period"] == "full")].iloc[0]
        assert ("принят" if p["prinyat"] else "не принят") == z["prinyat"] and p["prichina"] == z["prichina"]
        assert (s[s["ryad"] == T.IMYA[l]]["prinyat"] == z["prinyat"]).all()
    assert all(not izm[(l, 1)] for l in ("ogsh", "ogu")) and izm[("lpsh", 1)]  # Ог на h1 пуст


def test_og_na_h1_ravnyj_g19d_pobitno_v_ryadah():
    for per in ("full", "T2019", "Y2026", "pul2026_2017_2025"):
        g = pd.read_parquet(DAT / f"G19d_{per}_h1.parquet")["f"].to_numpy()
        for n in ("G21_og", "G21_ogsh", "G21_ogu", "G21_ogsh_k", "G21_ogu_k"):
            np.testing.assert_array_equal(pd.read_parquet(DAT / f"{n}_{per}_h1.parquet")["f"].to_numpy(), g)


def test_g21_ravno_g19d_pobitno_esli_nichego_ne_prinyato_i_inache_vybrannomu_sloyu():
    prin = prinyato()
    for per in ("full", "T2019", "Y2026", "pul2026_2017_2025"):
        for h in HS:
            a, b = pd.read_parquet(DAT / f"G21_{per}_h{h}.parquet"), pd.read_parquet(DAT / f"G19d_{per}_h{h}.parquet")
            assert len(a) == len(b) and (a[["ticker", "date", "tp"]].to_numpy() == b[["ticker", "date", "tp"]].to_numpy()).all()
            if not prin:
                np.testing.assert_array_equal(a["f"].to_numpy(), b["f"].to_numpy())
            elif len(prin) == 1:  # принят один слой — Г21 побитно равен его ряду
                np.testing.assert_array_equal(a["f"].to_numpy(), pd.read_parquet(DAT / f"{T.IMYA[prin[0]]}_{per}_h{h}.parquet")["f"].to_numpy())
    assert (len(list(DAT.glob("G21r_*"))) == 12) == bool(prin) and (len(list(DAT.glob("S21r_*"))) == 12) == bool(prin)


def test_ryady_f_rv_loss_polozhitelnye_chislo_failov_i_stroki_2026_tolko_do_03_02():
    f = sorted(DAT.glob("*.parquet"))
    assert len(f) == (10 + 2 * bool(prinyato())) * 4 * 3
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


def test_shirota_itog_ravan_summe_po_godam_perechni_dat_tekstom_i_soglasovany_s_chislom_dat():
    s = rd("SHIROTA")
    assert set(s["sloj"]) == {T.NAZV[l] for l in T.SLOI} and len(s) == 3 * 3 * 10
    for (l, h), g in s.groupby(["sloj", "h"]):
        god = g[g["god"] > 0]
        for c in ("n_dat", "n_dat_shirota", "n_strok", "n_srab", "n_srab_ishodnyj"):
            assert g[g["god"] == 0][c].iloc[0] == god[c].sum(), (l, h, c)
        assert (god["n_srab"] >= 0).all() and (god["n_srab"] <= god["n_strok"]).all()
        if l != "Лп-ш":
            assert (god["n_srab"] <= god["n_srab_ishodnyj"]).all() or l == "Ог-у"  # условие Ог-ш лишь убирает срабатывания исходного слоя
        for x in god.itertuples():
            for c in ("daty_shirota", "daty_srab"):
                t = getattr(x, c)
                dates = t.split() if isinstance(t, str) else []
                assert all(re.fullmatch(DATA, d) for d in dates)
                assert (len(dates) > 0) == (x.god in (2019, 2022) and (x.n_dat_shirota if c == "daty_shirota" else x.n_srab) > 0) or (x.god not in (2019, 2022) and not dates)
            if x.god in (2019, 2022) and isinstance(x.daty_shirota, str):
                assert len(x.daty_shirota.split()) == x.n_dat_shirota
    og1 = s[(s["sloj"].isin(["Ог-ш", "Ог-у"])) & (s["h"] == 1)]
    assert (og1[["n_dat_shirota", "n_srab", "n_srab_ishodnyj"]] == 0).all().all()  # Ог на h1 пуст
    lp = s[(s["sloj"] == "Лп-ш") & (s["god"] == 2019)]
    assert (lp["n_srab"] == 0).all() and (lp["n_dat_shirota"] == 0).all()  # в 2019 году v ни разу не в хвосте у всего рынка


def test_ogsh_srabatyvaet_tolko_na_datah_s_shirinoj_ne_menshe_poloviny_dlya_2019_i_2022():
    s = rd("SHIROTA")
    for h in (5, 22):
        for god in (2019, 2022):
            x = s[(s["sloj"] == "Ог-ш") & (s["h"] == h) & (s["god"] == god)].iloc[0]
            sr = set(x["daty_srab"].split()) if isinstance(x["daty_srab"], str) else set()
            sh = set(x["daty_shirota"].split()) if isinstance(x["daty_shirota"], str) else set()
            assert sr == sh  # на дате с широтой ≥ 0,5 у бумаг в хвосте срабатывает слой; на прочих — нет


def test_stroki_po_15_i_daty_tekstom():
    s = rd("STROKI")
    assert s.groupby(["sloj", "h", "vid"]).size().max() <= 15 and set(s["vid"]) == {"vyigrysh", "proigrysh"}
    for c in ("date", "tp"):
        assert s[c].astype(str).str.fullmatch(DATA).all()
    assert (s[s["vid"] == "vyigrysh"]["delta_poteri"] < 0).all() and (s[s["vid"] == "proigrysh"]["delta_poteri"] > 0).all()
    assert (pd.to_datetime(s["date"]) < pd.to_datetime(s["tp"])).all() and set(zip(s["sloj"], s["h"])) >= {("Лп-ш", 1), ("Ог-ш", 22), ("Ог-у", 5)} and not {("Ог-ш", 1), ("Ог-у", 1)} & set(zip(s["sloj"], s["h"]))
    assert (s[s["sloj"].isin(["Ог-ш", "Ог-у"])]["popravka"] > 0).all() and (s[s["sloj"] == "Ог-ш"]["shirina"] >= 0.5).all()  # Ог-ш срабатывает только при широте ≥ 0,5


def test_znach_holm_3_i_9_i_pary_sloj_protiv_g19d():
    z = rd("ZNACH")
    assert {"G19d", *T.IMYA.values(), "G21", *[f"{x}_vs_G19d" for x in T.IMYA.values()]} <= set(z["pravilo"])
    for c in ("p2", "p2_hln", "p2_holm3", "p2_holm9"):
        assert z[c].dropna().between(0, 1).all()
    assert z[z["period"] == "full"]["p2_holm3"].notna().all() and z[z["period"] != "full"]["p2_holm3"].isna().all()  # Холм 3 — только три горизонта full
    assert (z["p2_holm9"] >= z["p2"] - 1e-15).all()
    assert set(z["period"]) == {"full", "full_bez2022", "T2019"} and (z[z["period"] == "full"].groupby("pravilo").size() == 3).all()


def test_blok_chisel_otcheta_ravno_peresborke_iz_tablic_i_stroki_ne_shire_60_znakov():
    t = (OUT / B.OTCHET).read_text()
    a, b = t.index(B.METKA_OT) + len(B.METKA_OT), t.index(B.METKA_DO)
    blok = t[a:b].strip().removeprefix("```").removesuffix("```").strip("\n")
    assert blok == B.blok(OUT)
    assert max(len(x) for x in blok.split("\n")) <= B.SHIRINA
    assert t.count("<!--") == 2


def test_reestry_lista_stroki_rez_na_full_i_t2019_i_nakopitelnyj_schet_ne_ubyvaet():
    p, o = rd("POPYTKI_k21"), rd("OTKRYTIYA_k21")
    assert set(p["kartochka"]) == {T.KARTOCHKA} and p["nomer"].tolist() == list(range(1, len(p) + 1)) and set(p["krug"]) == {21}
    r = rd("REZ")
    for x in p[p["period"].isin(["full", "T2019"]) & ~p["pravilo"].str.endswith("_urez_pul")].itertuples():
        assert x.m17 == pytest.approx(r[(r["pravilo"] == x.pravilo) & (r["h"] == x.gorizont) & (r["period"] == x.period)]["m17"].iloc[0], abs=1e-15)
    assert len(o) == len(p[p["period"].isin(["full", "T2019"])]) and (o[["nakop_chisla_full", "nakop_chisla_T2019"]].diff().dropna() >= 0).all().all()
    assert all(re.fullmatch(r"G21_(ogsh|ogu|lpsh)(_k)?(_urez_pul)?|G21_(og|lp)(_urez_pul)?|G21r?(_urez_pul)?|S21r(_urez_pul)?", x) for x in p["pravilo"])
