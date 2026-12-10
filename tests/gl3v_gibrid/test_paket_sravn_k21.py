"""Пакет Z50: сравнение цепочек Г7д, Г19д, Г19р, Г21, Г21р, С21р. Пары: Г21/Г19д, Г21р/Г21, С21р/Г21р (Г7д, Г19д, Г19р — рядом, в пары не входят — кроме Г19д как предыдущей в первой паре). Синтетика с известным ответом: каждая следующая лучше —
плюс и малое p, 17 бумаг лучше; равные ряды — p = 1; следующая хуже — минус; значимость каждой цепочки против HAR-J (раздел `znach_harj`): лучше HAR-J — малое p, равна HAR-J — p = 1, хуже — p1 около 1; Холм на 3 (full) и на 9 (по цепочке) не меньше p;
мутации «знак наоборот» (подмена `metr.d_t`), «пара наоборот», «Холм без поправки» ловятся; Σ разностей вкладов по годам = разность М17; на настоящих рядах (круги 13, 19, 21) — число бумаг и разность М17 из файлов рядов против записанной таблицы
(если она есть)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import metr, paket_sravn_k18 as SK, paket_sravn_k21 as S21, znach as Z
from tests.gl3v_gibrid.test_paket import panel17
from tests.gl3v_gibrid.test_paket_s import REPO

GOR = (1, 5, 22)
CEPI = S21.CEPI
PARY = S21.PARY
LESTNICA = dict(G7d=0.7, G19d=0.6, G19r=0.5, G21=0.4, G21r=0.3, S21r=0.1)  # в парах каждая следующая лучше предыдущей; HAR-J хуже всех
HARJ = 0.9


def sreza(sig: dict, seed: int = 5, harj: float = HARJ) -> dict:
    """17 бумаг, 02.01.2017 – 02.02.2026; f_<цепочка> = rv·exp(σ·ε) — чем меньше σ, тем лучше ряд; `f_harj` — тоже ряд (σ = harj)."""
    M = panel17(pd.bdate_range("2017-01-02", "2026-02-02"), {**{f"f_{c}": s for c, s in sig.items()}, "f_harj": harj}, seed=seed)
    full = M[M["date"] <= "2025-12-31"].reset_index(drop=True)
    t19 = M[(M["date"] >= "2018-11-01") & (M["date"] <= "2019-12-31")].reset_index(drop=True)
    return {(p, h): x for h in GOR for p, x in (("full", full), ("T2019", t19), ("full2026", M))}


def qlike_m17(P: pd.DataFrame, col: str) -> float:
    r = P["rv"] / P[col]
    return float((r - np.log(r) - 1).groupby(P["ticker"]).mean().mean())


@pytest.fixture(scope="module")
def tab_lestnica():
    return S21.tablica(sreza(LESTNICA))


def test_tri_pary_i_shest_cepochek():
    assert CEPI == ("G7d", "G19d", "G19r", "G21", "G21r", "S21r")
    assert PARY == (("G21", "G19d"), ("G21r", "G21"), ("S21r", "G21r"))
    assert [SK.NAZV[c] for c in CEPI] == ["Г7д", "Г19д", "Г19р", "Г21", "Г21р", "С21р"]


def test_kazhdaya_sleduyushchaya_luchshe_izvestnyj_otvet(tab_lestnica):
    t, D = tab_lestnica, sreza(LESTNICA)
    for a, b in PARY:
        for h in GOR:
            r = t[(t["razdel"] == "shest_chisel") & (t["period"] == "2017–2025") & (t["h"] == h)].iloc[0]
            assert r[f"raznost_{a}_{b}"] == pytest.approx(qlike_m17(D[("full", h)], f"f_{a}") - qlike_m17(D[("full", h)], f"f_{b}"), abs=1e-12) and r[f"raznost_{a}_{b}"] < 0
            c = t[(t["razdel"] == "po_bumagam_chislo") & (t["period"] == "2017–2025") & (t["h"] == h) & (t["klyuch"] == SK.para(a, b))].iloc[0]
            assert (c["chislo_luchshe"], c["chislo_ravno"], c["chislo_huzhe"]) == (17, 0, 0)
            p = t[(t["razdel"] == "poparno") & (t["period"] == "2017–2025") & (t["h"] == h) & (t["para"] == SK.para(a, b))].iloc[0]
            assert p["mean_d"] > 0 and p["dm"] > 0 and p["p1"] < 1e-6 and p["p2"] == pytest.approx(2 * p["p1"], rel=1e-9) and p["p2_hln"] < 1e-6
            assert p["mean_d"] * p["T"] == pytest.approx(-p["raznost"], rel=1e-9)
            assert p["p2_holm3h"] >= p["p2"] and p["p2_hln_holm3h"] >= p["p2_hln"]


def test_poparno_chetyre_sreza_i_tri_pary_s_imenami_kruga_21(tab_lestnica):
    p = tab_lestnica[tab_lestnica["razdel"] == "poparno"]
    assert len(p) == 3 * 4 * 3
    assert set(p["period"]) == {"2017–2025", "2017–2025 без 2022", "тест 2019", "2017–03.02.2026 (пул 2026)"}
    assert set(p["para"]) == {"Г21 против Г19д", "Г21р против Г21", "С21р против Г21р"}


def test_g7d_g19d_g19r_v_chislah_est_a_v_parah_net_krome_g19d_kak_predydushchej(tab_lestnica):
    t = tab_lestnica
    assert {"m17_G7d", "m17_G19d", "m17_G19r"} <= set(t.columns) and not any(c.startswith("raznost_") and ("G7d" in c or "G19r" in c) for c in t.columns)
    assert not t["para"].dropna().str.contains("Г7д|Г19р").any()


def test_ravnye_ryady_chislo_ravno_i_p_edinica():
    D = sreza(dict(G7d=0.3))
    D = {k: v.assign(**{f"f_{c}": v["f_G7d"] for c in CEPI[1:]}) for k, v in D.items()}
    t = S21.tablica(D)
    c = t[(t["razdel"] == "po_bumagam_chislo") & (t["period"] == "2017–2025")]
    assert (c["chislo_ravno"] == 17).all() and (c["chislo_luchshe"] == 0).all() and (c["chislo_huzhe"] == 0).all()
    p = t[(t["razdel"] == "poparno") & (t["period"] == "2017–2025")]
    assert (p["p2"] == 1.0).all() and (p["mean_d"] == 0.0).all() and (p["raznost"] == 0.0).all()


def test_sleduyushchaya_huzhe_znak_obratnyj():
    t = S21.tablica(sreza(dict(G7d=0.1, G19d=0.2, G19r=0.3, G21=0.4, G21r=0.5, S21r=0.7)))
    p = t[(t["razdel"] == "poparno") & (t["period"] == "2017–2025")]
    assert (p["mean_d"] < 0).all() and (p["p1"] > 0.99).all() and (p["raznost"] > 0).all()
    assert (t[(t["razdel"] == "po_bumagam_chislo") & (t["period"] == "2017–2025")]["chislo_huzhe"] == 17).all()


def test_tolko_pervaya_para_luchshe_ostalnye_ravny():
    """Г21 лучше Г19д, Г21р = Г21, С21р = Г21р: у первой пары 17 бумаг лучше, у двух других — равны."""
    D = sreza(dict(G7d=0.6, G19d=0.6, G19r=0.6, G21=0.1))
    D = {k: v.assign(f_G21r=v["f_G21"], f_S21r=v["f_G21"]) for k, v in D.items()}
    t = S21.tablica(D)
    c = t[(t["razdel"] == "po_bumagam_chislo") & (t["period"] == "2017–2025") & (t["h"] == 1)].set_index("klyuch")
    assert c.loc["Г21 против Г19д", "chislo_luchshe"] == 17
    assert c.loc["Г21р против Г21", "chislo_ravno"] == 17 and c.loc["С21р против Г21р", "chislo_ravno"] == 17
    p = t[(t["razdel"] == "poparno") & (t["period"] == "2017–2025") & (t["h"] == 1)].set_index("para")
    assert p.loc["Г21 против Г19д", "p2"] < 1e-6 and p.loc["Г21р против Г21", "p2"] == 1.0


def test_mutaciya_znak_poparnogo_testa_naoborot_lovitsya(monkeypatch):
    D = sreza(LESTNICA)

    def verno() -> bool:
        p = [r for r in SK.poparno(D, PARY) if r["period"] == "2017–2025" and r["h"] == 1]
        return all(r["mean_d"] > 0 and r["p1"] < 0.01 for r in p)

    assert verno()
    orig = metr.d_t
    monkeypatch.setattr(SK.metr, "d_t", lambda P, a, b, god=(2017, 2025), *k, **w: orig(P, b, a, god, *k, **w))
    assert not verno()


def test_mutaciya_para_naoborot_menyaet_znak_raznosti():
    """Если пары заданы (предыдущая, следующая) вместо (следующая, предыдущая), разность М17 меняет знак — тест выигрыша ловит."""
    D = sreza(LESTNICA)
    verno = SK.m17_razdely(D, CEPI, PARY)
    naoborot = SK.m17_razdely(D, CEPI, tuple((b, a) for a, b in PARY))
    r1 = next(r for r in verno if r["period"] == "2017–2025" and r["h"] == 1 and r["razdel"] == "shest_chisel")
    r2 = next(r for r in naoborot if r["period"] == "2017–2025" and r["h"] == 1 and r["razdel"] == "shest_chisel")
    assert r1["raznost_G21_G19d"] < 0 < r2["raznost_G19d_G21"]


def test_po_godam_summa_vklada_raznosti_ravna_raznosti_m17(tab_lestnica):
    t = tab_lestnica
    for h in GOR:
        y = t[(t["razdel"] == "po_godam") & (t["period"] == "2017–2025") & (t["h"] == h)]
        r = t[(t["razdel"] == "shest_chisel") & (t["period"] == "2017–2025") & (t["h"] == h)].iloc[0]
        assert len(y) == 9
        for a, b in PARY:
            assert y[f"vklad_raznost_{a}_{b}"].sum() == pytest.approx(r[f"raznost_{a}_{b}"], abs=1e-12)
        assert t[(t["razdel"] == "po_godam") & (t["period"].str.startswith("05.01")) & (t["h"] == h)]["klyuch"].tolist() == ["2026"]


def test_rmse_mae_shest_cepochek_izvestnyj_otvet():
    D = sreza(dict(G7d=0.6, G19d=0.6, G19r=0.6, G21=0.6, G21r=0.6, S21r=0.6))
    D = {k: v.assign(f_G21=v["rv"], f_S21r=v["rv"] * 2) for k, v in D.items()}
    x = next(r for r in SK.rmse_mae(D, CEPI) if r["period"] == "2017–2025" and r["h"] == 1)
    assert x["rmse_G21"] == 0.0 and x["mae_G21"] == 0.0 and x["rmse_S21r"] > 0
    assert x["mae_S21r"] == pytest.approx(float(D[("full", 1)]["rv"].mean()) * 1e4, rel=1e-12)


def test_soedinit_otkaz_pri_raznyh_rv_i_dline():
    D = sreza(dict(G7d=0.3))
    Ds = {c: {k: v.rename(columns={"f_G7d": "f_gib"}) for k, v in D.items()} for c in CEPI}
    assert SK.soedinit(Ds, CEPI)[("full", 1)][[f"f_{c}" for c in CEPI]].notna().all().all()
    with pytest.raises(ValueError):
        SK.soedinit({**Ds, "S21r": {k: v.assign(rv=v["rv"] * 1.01) for k, v in Ds["S21r"].items()}}, CEPI)
    with pytest.raises(ValueError):
        SK.soedinit({**Ds, "G21r": {k: v.iloc[:-1] for k, v in Ds["G21r"].items()}}, CEPI)


# ---- значимость против HAR-J ------------------------------------------------------------------------------------------------------------------
def test_znach_harj_sostav_strok_i_periody(tab_lestnica):
    z = tab_lestnica[tab_lestnica["razdel"] == "znach_harj"]
    assert len(z) == 6 * (3 * 3 + 3) and set(z["cepochka"]) == set(CEPI)
    assert set(z["period"]) == {"2017–2025", "2017–2025 без 2022", "тест 2019", "2017–03.02.2026 (пул 2026)"}
    assert z[z["period"] == "2017–03.02.2026 (пул 2026)"]["p2_holm9"].isna().all()  # по 03.02.2026 — без Холма


def test_znach_harj_luchshe_harj_malyj_p_i_holm_ne_menshe_p(tab_lestnica):
    z = tab_lestnica[tab_lestnica["razdel"] == "znach_harj"]
    k = z[z["period"] != "2017–03.02.2026 (пул 2026)"]
    assert (k["mean_d"] > 0).all() and (k["p2"] < 1e-6).all() and (k["p2_hln"] < 1e-5).all() and (k["m17_pravilo"] < k["m17_harj"]).all()
    for c in ("p2", "p2_hln", "p1"):
        assert (k[f"{c}_holm9"] >= k[c] - 1e-300).all() and (k[k["period"] == "2017–2025"][f"{c}_holm3"] >= k[k["period"] == "2017–2025"][c] - 1e-300).all()
    assert k[k["period"] != "2017–2025"]["p2_holm3"].isna().all()  # Холм на 3 — только три горизонта full


def test_znach_harj_ravnaya_harj_p_edinica_a_hudshaya_znak_obratnyj():
    D = sreza(dict(G7d=0.3, G19d=0.3, G19r=0.3, G21=0.3, G21r=0.3, S21r=0.3), harj=0.3)
    D = {k: v.assign(f_G21=v["f_harj"], f_S21r=v["rv"] * np.exp(1.5 * np.random.default_rng(2).normal(size=len(v)))) for k, v in D.items()}
    z = pd.DataFrame(S21.znach_harj(D))
    a = z[(z["cepochka"] == "G21") & (z["period"] == "2017–2025")]
    assert (a["p2"] == 1.0).all() and (a["mean_d"] == 0.0).all()  # ряд равен HAR-J — различия нет
    b = z[(z["cepochka"] == "S21r") & (z["period"] == "2017–2025")]
    assert (b["mean_d"] < 0).all() and (b["p1"] > 0.99).all()  # хуже HAR-J — знак обратный


def test_znach_harj_mutaciya_znak_lovitsya_a_holm_na_3_i_na_9_ravny_izvestnomu_otvetu(monkeypatch):
    D = sreza(dict.fromkeys(CEPI, 0.5), harj=0.51)  # умеренное преимущество над HAR-J: p порядка 1e-3, Холм заметен
    z0 = pd.DataFrame(S21.znach_harj(D))
    g = z0[(z0["cepochka"] == "G21") & (z0["period"] != "2017–03.02.2026 (пул 2026)")]
    f = g[g["period"] == "2017–2025"].sort_values("h")
    np.testing.assert_allclose(f["p2_holm3"].to_numpy(), Z.holm(f["p2"].to_numpy()), rtol=1e-12)  # Холм на 3 — три горизонта full
    np.testing.assert_allclose(g["p2_holm9"].to_numpy(), Z.holm(g["p2"].to_numpy()), rtol=1e-12)  # Холм на 9 — три горизонта × три среза
    assert (f["p2_holm3"] > f["p2"]).all() and (g["p2_holm9"] >= g["p2_holm3"].fillna(0)).all() and (g["p2_holm9"] > g["p2"]).all()  # мутация «Холм без поправки» (holm = p) ловится
    orig = metr.d_t
    monkeypatch.setattr(Z.metr, "d_t", lambda P, a, b, god=(2017, 2025), *k, **w: orig(P, b, a, god, *k, **w))
    z1 = pd.DataFrame(S21.znach_harj(D))
    assert (z0[z0["period"] == "2017–2025"]["mean_d"] > 0).all() and (z1[z1["period"] == "2017–2025"]["mean_d"] < 0).all()  # мутация «знак наоборот» ловится


# ---- настоящие ряды ---------------------------------------------------------------------------------------------------------------------------
TABL = REPO / "docs/plany/gibrid/paket/SRAVNENIE_K21.csv"
V21 = REPO / "data/regen/gl3v_gibrid/krug_21"


def ryad(c: str, h: int) -> pd.DataFrame:
    return pd.read_parquet(S21.KATALOGI[c] / f"{c}_full_h{h}.parquet")


@pytest.mark.skipif(not TABL.exists() or not (V21 / "S21r_full_h1.parquet").exists(), reason="нет таблицы сравнения или рядов в копии")
def test_chislo_bumag_i_raznost_iz_faylov_ryadov_sovpadayut_s_tablicej():
    t = pd.read_csv(TABL)
    for h in GOR:
        q = {}
        for c in CEPI:
            R = ryad(c, h)
            r = R["rv"] / R["f"]
            q[c] = (r - np.log(r) - 1).groupby(R["ticker"]).mean()
        assert len(q["G21"]) == 17
        for a, b in PARY:
            x = t[(t["razdel"] == "po_bumagam_chislo") & (t["period"] == "2017–2025") & (t["h"] == h) & (t["klyuch"] == SK.para(a, b))].iloc[0]
            assert int(x["chislo_luchshe"]) == int((q[a] < q[b]).sum()) and int(x["chislo_huzhe"]) == int((q[a] > q[b]).sum())
            r_ = t[(t["razdel"] == "shest_chisel") & (t["period"] == "2017–2025") & (t["h"] == h)].iloc[0]
            assert r_[f"raznost_{a}_{b}"] == pytest.approx(float(q[a].mean() - q[b].mean()), abs=1e-12)


@pytest.mark.skipif(not TABL.exists(), reason="нет таблицы сравнения в копии")
def test_znachimost_harj_v_tablice_ravna_znacheniyam_zhurnala_kruga_21():
    z = pd.read_csv(TABL)
    z = z[(z["razdel"] == "znach_harj") & (z["period"] == "2017–2025")].set_index(["cepochka", "h"])
    assert z.loc[("G19d", 22), "p2"] == pytest.approx(0.01201354, rel=1e-6) and z.loc[("G21", 22), "p2"] == pytest.approx(0.0845857, rel=1e-6)  # Г19д 0,012; Г21 0,085 (журнал, `krug_21/ZNACH.csv`)
    assert z.loc[("G21r", 22), "p2"] == pytest.approx(0.0777968, rel=1e-6) and z.loc[("S21r", 22), "p2"] == pytest.approx(0.1343165, rel=1e-6)
    p = pd.read_csv(TABL)
    p = p[(p["razdel"] == "poparno") & (p["period"] == "2017–2025") & (p["h"] == 22) & (p["para"] == "Г21 против Г19д")].iloc[0]
    assert p["p2"] == pytest.approx(0.313989, rel=1e-5)  # Г21 против Г19д на h22 full — p 0,31
