"""Список правил, окно теста 2019, A-мета, потолки и реестры круга 1 (Z03): известные ответы на синтетике."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from models_v2.gl3v.gibrid import krug1, metr, potolki as POT, pravila_a as A
from tests.gl3v_gibrid.test_smes import sint


def panel17(f_of, n=60, seed=0, year="2020-01-02"):
    """17 бумаг × n дней; f_of(rng, i, rv) → (f_harj, f_lgbm, f_xgb); столбцы потолков: f_A2 — геометрическое среднее."""
    rng = np.random.default_rng(seed)
    D = pd.bdate_range(year, periods=n)
    rows = []
    for i in range(17):
        for d in D:
            rv = float(np.exp(rng.normal(-8, 0.3)))
            f = f_of(rng, i, rv)
            rows.append(dict(ticker=f"T{i:02d}", date=d, tp=d + pd.Timedelta(days=1), rv=rv, f_harj=f[0], f_lgbm=f[1], f_xgb=f[2]))
    P = pd.DataFrame(rows)
    P["f_A2"] = np.exp(np.log(P[["f_harj", "f_lgbm", "f_xgb"]]).mean(axis=1))
    return P


def noisy(rng, i, rv):
    return [rv * float(np.exp(rng.normal(0, s))) for s in (0.3, 0.4, 0.5)]


def test_spisok_30_pravil_kartochki():
    pr = A.spisok_pravil()
    names = [p.imya for p in pr]
    assert len(pr) == 30 and len(set(names)) == 30
    assert [p.tip for p in pr].count("A3") == 16 and [p.tip for p in pr].count("A4") == 12
    assert names[:2] == ["A1", "A2"] and pr[0].log is False and pr[1].log is True
    assert {p.W for p in pr if p.tip == "A3"} == {63, 126, 252, 504} and {p.W for p in pr if p.tip == "A4"} == {252, 504, None}


def test_meta_postoyanna_vnutri_mesyaca_i_do_126_dat_A2():
    it = A.schitat(sint(n=320, h=3))
    R = it.R
    for m0 in np.unique(R.m0):
        assert len(set(it.vybor[R.m0 == m0])) == 1
    ranniye = np.unique(it.vybor[R.nk < 126])
    assert list(ranniye) == [[p.imya for p in it.pravila].index("A2")]
    assert (it.mesyatsy["pravilo"].iloc[0] == "A2") and np.isnan(it.mesyatsy["m17_istorii"].iloc[0])


def test_okno_testa_2019_istoriya_full_do_2018_i_stroki_t2019():
    cols = ["ticker", "date", "tp", "rv", "f_harj", "f_lgbm", "f_xgb"]
    full = sint(n=700, h=2)[cols].assign(v_m17=True)  # 2017-01-02 … 2019-09
    t19 = full.assign(f_harj=full["f_harj"] * 2.0)
    out = A.stroki_dlya_oceny(full, t19)
    y = out["date"].dt.year
    a, b = out[y <= 2018], out[y == 2019]
    assert len(a) == (full["date"].dt.year <= 2018).sum() and len(b) == (t19["date"].dt.year == 2019).sum()
    fa = full[full["date"].dt.year <= 2018].reset_index(drop=True)
    assert np.allclose(a["f_harj"].to_numpy(), fa["f_harj"].to_numpy())  # 2017–2018 — из общего прогона
    fb = full[full["date"].dt.year == 2019]
    assert np.allclose(b["f_harj"].to_numpy(), 2.0 * fb["f_harj"].to_numpy())  # 2019 — из ряда T2019
    assert not out["date"].dt.year.gt(2019).any()


def test_kalibrovka_izvestnyj_otvet_zamknutaya_formula_i_nol():
    P = panel17(lambda rng, i, rv: [rv * (1 + i / 5), rv, rv])  # f_A2 = rv·(1 + i/5)^{1/3}: отношение постоянно по бумаге
    r = {x["variant"]: x["m17"] for x in POT.kalibrovka(P)}
    assert all(abs(v) < 1e-12 for v in r.values())  # множитель задним числом убирает постоянный перекос
    Q = panel17(noisy)
    rr = Q["rv"] / Q["f_A2"]
    ref = float(np.mean([math.log(g.mean()) - np.log(g).mean() for _, g in rr.groupby(Q["ticker"])]))
    assert math.isclose({x["variant"]: x["m17"] for x in POT.kalibrovka(Q)}["bumaga"], ref, rel_tol=1e-9)


def test_kalibrovka_mesyac_ne_huzhe_goda_ne_huzhe_bumagi():
    Q = panel17(noisy, n=120)
    r = {x["variant"]: x["m17"] for x in POT.kalibrovka(Q)}
    assert r["bumaga_mes"] <= r["bumaga_god"] + 1e-12 <= r["bumaga"] + 1e-12
    k = {x["variant"]: x["m17"] for x in POT.kontrol_konstanta(Q)}
    assert set(k) == set(r)


def test_vybor_potolok_stroka_ne_huzhe_komponent_i_bumagi_goda():
    Q = panel17(noisy, n=100)
    p = {x["potolok"]: x["m17"] for x in POT.vybor(Q)}
    komp = [metr.m17(Q, f"f_{c}", (2020, 2020)) for c in ("harj", "lgbm", "xgb")]
    assert p["vybor_stroka"] <= p["vybor_bumaga_god"] <= min(komp) + 1e-12
    s = iter(range(10**6))

    def chet_nechet(rng, i, rv):  # в каждой строке один из HAR-J / LightGBM точен, другой втрое выше
        return [rv, rv * 3, rv * 3] if next(s) % 2 else [rv * 3, rv, rv * 3]

    Z = panel17(chet_nechet)
    assert abs(POT.vybor(Z)[0]["m17"]) < 1e-12 and metr.m17(Z, "f_harj", (2020, 2020)) > 0.1


def test_staticheskaya_smes_izvestnyj_otvet():
    P = panel17(lambda rng, i, rv: [rv * 2, rv, rv * 3])  # LightGBM точен
    for r in POT.staticheskie(P):
        assert abs(r["m17"]) < 1e-9, r
        assert r["w"][1] > 0.99


def test_vklad_summa_ravna_m17_i_mesyacy_skladyvayutsya_v_god():
    P = panel17(noisy, n=130)
    v = POT.vklad(P, ["f_harj", "f_A2"])
    for c in ("f_harj", "f_A2"):
        x = v[v["ryad"] == c]
        god = x[x["mes"] == 0]
        assert math.isclose(god["vklad"].sum(), metr.m17(P, c, (2020, 2020)), rel_tol=1e-12)
        assert math.isclose(x[x["mes"] > 0]["vklad"].sum(), god["vklad"].sum(), rel_tol=1e-12)
        assert math.isclose(god["dolya"].sum(), 1.0, rel_tol=1e-12) and math.isclose(god["dolya_strok"].sum(), 1.0, rel_tol=1e-12)


def test_korr_oshibok_odinakovye_i_nezavisimye():
    P = panel17(lambda rng, i, rv: [rv * 1.5, rv * 1.5, rv * float(np.exp(rng.normal(0, 0.4)))], n=200)
    k = POT.korr(P)
    a = k[(k["god"] == "all")].set_index("para")
    assert abs(a.loc["harj_lgbm", "korr_obshch"] - 1) < 1e-12
    assert abs(a.loc["harj_xgb", "korr_obshch"]) < 0.1


def test_otkrytiya_nakopitelnyj_schet_i_reestr_idempotentno(tmp_path):
    pop = pd.DataFrame(dict(krug=1, kartochka="K01", pravilo=["A1", "A1", "A1", "A_meta", "A1", "kal_x"], gorizont=[1, 5, 1, 1, 1, 1],
                            period=["full", "full", "T2019", "full", "full_bez2022", "full"], m17=[0.3] * 6,
                            pometka=["по карточке"] * 5 + ["потолок"]))
    o = krug1.otkrytiya(pop)
    assert len(o) == 5 and o["vid"].tolist().count("потолок") == 1  # full_bez2022 — срез, не открытие
    last = o.iloc[-1]
    assert (last["nakop_pary_full"], last["nakop_chisla_full"], last["nakop_pary_T2019"]) == (3, 4, 1)  # A1, A_meta, kal_x × full; 4 числа full
    path = tmp_path / "POPYTKI.csv"
    assert krug1.reestr(path, pop, True) and len(pd.read_csv(path)) == 6
    assert krug1.reestr(path, pop, True) and len(pd.read_csv(path)) == 6  # повтор не дописывает
    assert krug1.reestr(path, pop, False)
    assert not krug1.reestr(path, pop.assign(m17=0.31), False)  # расхождение ловится
    assert pd.read_csv(path)["nomer"].tolist() == [1, 2, 3, 4, 5, 6]
