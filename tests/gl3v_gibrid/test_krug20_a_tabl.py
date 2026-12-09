"""Круг 20, часть А (Z45, К23): записанные таблицы, ряды, реестры и отчёт согласованы между собой и с условием задания. Г19д — шесть чисел круга 19 (`vtoroj`); приращения `SLOI_A` = разности `REZ_A`; принятие пересчитывается из `REZ_A` по правилу К23;
Г20а при «не принят» совпадает с Г19д побитно; сумма вкладов слоя по годам = приращение full; в `METKI_A` сумма g² попаданий под метку не больше суммы g² не объявленных гэпов, год-строки складываются в итог; реестры нарастают на единицу; блок чисел отчёта = пересборка из таблиц, строки ≤ 60 знаков."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug20_a as K, krug20_a_tabl as T

OUT = T.OUT_T
G19D = {("full", 1): 0.291950, ("full", 5): 0.562499, ("full", 22): 0.736664, ("T2019", 1): 0.225328, ("T2019", 5): 0.332797, ("T2019", 22): 0.395381}


@pytest.fixture(scope="module")
def rez():
    return pd.read_csv(OUT / "REZ_A.csv")


def m(r, imya, h, per):
    return float(r[(r["pravilo"] == imya) & (r["h"] == h) & (r["period"] == per)]["m17"].iloc[0])


def test_g19d_shest_chisel_kruga_19_vtoroj(rez):
    for (per, h), v in G19D.items():
        assert m(rez, "G19d", h, per) == pytest.approx(v, abs=5e-7)


def test_sloi_prirashcheniya_ravny_raznostyam_rez(rez):
    s = pd.read_csv(OUT / "SLOI_A.csv")
    assert len(s) == 3 * 3 * 3
    for r in s.itertuples():
        assert r.prirashchenie == pytest.approx(m(rez, r.ryad, r.h, r.period) - m(rez, "G19d", r.h, r.period), abs=1e-12)


def test_prinyatie_perescheta_iz_rez_po_pravilu_k23_i_g20a_ravno_g19d_esli_ne_prinyat(rez):
    s = pd.read_csv(OUT / "SLOI_A.csv")
    hs = [h for h in (1, 5, 22) if (s[(s["ryad"] == "G20a_sg") & (s["h"] == h)]["pust_na_gorizonte"] == "нет").all()]
    full_nizhe = all(m(rez, "G20a_sg", h, "full") < m(rez, "G19d", h, "full") for h in hs)
    t19_ne_vyshe = all(m(rez, "G20a_sg", h, "T2019") <= m(rez, "G19d", h, "T2019") + 1e-12 for h in hs)
    kontrol_bez_vyigrysha = all(m(rez, "G20a_sg_k", h, "full") >= m(rez, "G19d", h, "full") for h in hs)
    prinyat = bool(hs) and full_nizhe and t19_ne_vyshe and kontrol_bez_vyigrysha
    assert (s[s["ryad"] == "G20a_sg"]["prinyat"] == ("принят" if prinyat else "не принят")).all()
    base = "G20a_sg" if prinyat else "G19d"
    for h in (1, 5, 22):
        for per in ("full", "T2019", "full_bez2022"):
            assert m(rez, "G20a", h, per) == m(rez, base, h, per)


def test_ryady_g20a_sovpadayut_pobitno_s_g19d_ili_sloem_i_g19d_s_ryadami_kruga_19():
    s = pd.read_csv(OUT / "SLOI_A.csv")
    prinyat = (s[s["ryad"] == "G20a_sg"]["prinyat"] == "принят").all()
    for per in ("full", "T2019", "Y2026", "pul2026_2017_2025"):
        for h in (1, 5, 22):
            a, b = (pd.read_parquet(K.OUT_D / f"{x}_{per}_h{h}.parquet") for x in ("G20a", "G20a_sg" if prinyat else "G19d"))
            assert a["f"].to_numpy().tobytes() == b["f"].to_numpy().tobytes()
            assert list(a.columns) == ["ticker", "date", "tp", "f", "rv", "loss"]
            old = pd.read_parquet(K.K19_D / f"G19d_{per}_h{h}.parquet")
            assert np.abs(pd.read_parquet(K.OUT_D / f"G19d_{per}_h{h}.parquet")["f"].to_numpy() / old["f"].to_numpy() - 1).max() < 1e-9


def test_summa_vkladov_sloya_po_godam_ravna_prirashcheniyu_full(rez):
    g = pd.read_csv(OUT / "PO_GODAM_A.csv")
    for h in (1, 5, 22):
        assert g[g["h"] == h]["vklad_full_sg"].sum() == pytest.approx(m(rez, "G20a_sg", h, "full") - m(rez, "G19d", h, "full"), abs=1e-12)


def test_metki_chislo_popadanij_ne_bolshe_pomechennyh_summa_g2_pod_metkoj_ne_bolshe_neob_i_gody_skladyvayutsya_v_itog():
    t = pd.read_csv(OUT / "METKI_A.csv")
    assert (t["n_popadanij"] <= t["n_metka"]).all() and (t["summa_g2_popavshih"] <= t["summa_g2_neob"] + 1e-12).all()
    for h in (1, 5, 22):
        g, i = t[(t["h"] == h) & (t["god"] > 0)], t[(t["h"] == h) & (t["god"] == 0)].iloc[0]
        assert g["n_metka"].sum() == i["n_metka"] and g["n_popadanij"].sum() == i["n_popadanij"] and g["n_strok"].sum() == i["n_strok"]
        assert g["summa_g2_neob"].sum() == pytest.approx(i["summa_g2_neob"], abs=1e-12)
        q = g.sort_values("god").iloc[-1]
        assert q["q_konec"] == pytest.approx((q["a_q"] + 1) / (q["n_q"] + 21))


def test_stroki_a_do_15_vyigryshej_i_proigryshej_na_gorizont_znaki_i_poryadok():
    s = pd.read_csv(OUT / "STROKI_A.csv")
    for h in (1, 5, 22):
        for vid, znak in (("vyigrysh", -1), ("proigrysh", 1)):
            x = s[(s["h"] == h) & (s["vid"] == vid)]
            assert 0 < len(x) <= 15 and (np.sign(x["delta_poteri"]) == znak).all() and (x["term"] > 0).all()
            assert (x["delta_poteri"].is_monotonic_increasing if vid == "vyigrysh" else x["delta_poteri"].is_monotonic_decreasing)
            assert len(x) == 15 or h == 22  # меньше 15 — только где строк с таким знаком меньше (слагаемое на h22 почти пусто)


def test_reestry_kartochka_k23a_i_nakoplenie_otkrytij_na_edinicu():
    p, o = pd.read_csv(OUT / "POPYTKI_k20a.csv"), pd.read_csv(OUT / "OTKRYTIYA_k20a.csv")
    assert set(p["kartochka"]) == {"K23A"} and (p["nomer"] == np.arange(1, len(p) + 1)).all()
    assert len(o) == 15 and (o["nakop_chisla_full"].diff().fillna(0) + o["nakop_chisla_T2019"].diff().fillna(0)).max() == 1
    assert set(zip(o["pravilo"], o["period"], o["gorizont"])) == {(r, per, h) for r in ("G20a_sg", "G20a_sg_k") for per in ("full", "T2019") for h in (1, 5, 22)} | {("G20a_sg_urez_pul", "full", h) for h in (1, 5, 22)}


def test_blok_chisel_otcheta_ravno_peresborke_iz_tablic_i_stroki_ne_shire_60_znakov():
    txt = (OUT / T.OTCHET).read_text()
    blok = txt[txt.index(T.METKA_OT) + len(T.METKA_OT): txt.index(T.METKA_DO)].strip().removeprefix("```").removesuffix("```").strip("\n")
    assert blok == T.blok(OUT)
    assert max(len(x) for x in blok.splitlines()) <= 60
