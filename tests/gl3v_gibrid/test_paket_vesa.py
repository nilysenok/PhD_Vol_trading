"""Пакет Z11: эффективные веса, веса во времени, вычеркивание компонент и слоёв, ряды для стратегий и проверка сдвига; цепочка Г6п на настоящих рядах (если файлы есть).
Мутации: эластичность правил в уровнях заменена весами (сумма эффективных весов ≠ 1), слой ДВ не убран из варианта «без ДВ», проверка сдвига пропускает утечку на +1 день."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug5_g5 as G5, krug6_g6 as G6, paket_dannye as PD, paket_metr as PM, paket_sigma as SG, paket_vesa as PV, paket_vklad as PVK, pravila_dv as DV, pravila_p as PP, smes
from tests.gl3v_gibrid.test_krug5_g5 import sint_df

KRUG6 = Path(__file__).resolve().parents[2] / "data/regen/gl3v_gibrid/krug_6"
REZ6 = Path(__file__).resolve().parents[2] / "docs/plany/gibrid/krug_6/REZ.csv"


@lru_cache(maxsize=None)
def sint():
    df, cols, _ = sint_df()
    dd = G5.dd_df(df, cols)
    r = DV.pravila(dd, df, cols, True)
    return df, cols, dd, r, PP.Pul(dd, cols)


# ---- эффективные веса ---------------------------------------------------------------------------------------------------------------------------
def test_effektivnye_vesa_summa_1_i_vosproizvodyat_eplus():
    df, cols, dd, r, pul = sint()
    ef = PV.effektivnye(pul, r["vesa_pravil"], r["vesa_p3"], r["vesa_p2s"], r["Eplus"])  # внутри: правила из весов = Э+ (1e-9), сумма по строке = 1
    s = ef.groupby("god")["znachenie"].sum()
    np.testing.assert_allclose(s.to_numpy(), 1.0, atol=1e-12)
    assert set(ef["komponenta"]) == set(cols) and (ef["znachenie"] >= 0).all()


def test_effektivnye_vesa_rannie_stroki_izvestnyj_otvet():
    """До 126 известных дат правила P2, P4, P3, P2с — P1 (1/K), A2 — 1/3 на трёх закрытых, P1 — 1/K: вес j = (1/10)·(1/3 · [j закрытая]) + (9/10)/K."""
    df, cols, dd, r, pul = sint()
    F, E = PV.pravila_eps(pul, r["vesa_pravil"], r["vesa_p3"], r["vesa_p2s"])
    R = pul.R
    rano = np.flatnonzero(R.nk[R.m0[R.dj]] < smes.MIN_ISTORIYA)
    assert len(rano) > 20
    K = len(cols)
    want = 0.9 / K + 0.1 / 3 * np.array([c in PP.BAZA for c in cols])
    np.testing.assert_allclose(E.mean(axis=0)[rano], np.tile(want, (len(rano), 1)), atol=1e-12)
    assert F.shape == (len(df), 10) and E.shape == (10, len(df), K)


def test_mutaciya_elastichnost_urovnya_zamenena_vesami_lovitsya(monkeypatch):
    df, cols, dd, r, pul = sint()
    monkeypatch.setattr(PV, "_eps_uroven", lambda W, X: W)  # у P3 сумма весов не 1: вес вместо эластичности ломает Σ = 1
    with pytest.raises(ValueError):
        PV.effektivnye(pul, r["vesa_pravil"], r["vesa_p3"], r["vesa_p2s"], r["Eplus"])


def test_vesa_mesyacy_p2_summa_1_i_raschet_do_126_dat_ravnye():
    df, cols, dd, r, pul = sint()
    v = PV.vesa_mesyacy(pul, r["vesa_pravil"], r["vesa_p3"], r["vesa_p2s"])
    assert set(v["imya"]) == {"P2", "P3", "P2s"} and (v["znachenie"] >= -1e-12).all()
    p2 = v[v["imya"] == "P2"].groupby("klyuch")["znachenie"].sum()
    np.testing.assert_allclose(p2.to_numpy(), 1.0, atol=1e-9)
    rano = v[(v["n"] < smes.MIN_ISTORIYA) & (v["imya"] == "P3")]
    np.testing.assert_allclose(rano["znachenie"].to_numpy(), 1.0 / len(cols))


def test_mnozhiteli_mesyacy_izvestnyj_otvet():
    d = pd.to_datetime(["2025-03-01", "2025-03-08", "2025-03-09", "2025-04-05"])
    t = PV.mnozhiteli_mesyacy(d, [1, 1, 0, 2], [2.0, 4.0, 9.0, 0.5], [1.5, 1.5, 9.0, 0.7])
    a = t[(t["klyuch"] == "2025-03") & (t["komponenta"] == "m_bumagi")].iloc[0]
    assert a["znachenie"] == pytest.approx(3.0) and a["n"] == 2  # строка вне ячеек (код 0) не входит
    assert t[(t["klyuch"] == "2025-04") & (t["komponenta"] == "m_obshchij")].iloc[0]["znachenie"] == pytest.approx(0.7)


# ---- вклад: вычеркивание компонент и слоёв ---------------------------------------------------------------------------------------------------------
def test_bez_bazy_suzhaet_a2_i_vozvrashchaet():
    old = (smes.KOMP, PP.BAZA)
    with PVK.bez_bazy("f_xgb"):
        assert PP.BAZA == ("f_harj", "f_lgbm") and smes.KOMP == ("harj", "lgbm")
    assert (smes.KOMP, PP.BAZA) == old
    with PVK.bez_bazy("f_gru"):  # не закрытая — базовая тройка не меняется
        assert PP.BAZA == old[1]
    with pytest.raises(RuntimeError), PVK.bez_bazy("f_harj"):
        raise RuntimeError
    assert (smes.KOMP, PP.BAZA) == old  # возврат и при исключении


def test_sloi_variant_bez_dv_eto_g5p_a_bez_v2_eto_eplus():
    df, cols, dd, r, pul = sint()
    f, r1, c, _ = PVK.cepochka_g6p(df, cols)
    sl = PVK.varianty_sloev(df, cols, f, r1, c)
    dv = DV.maska(c["gap"], c["yach"])
    assert dv.sum() >= 3
    np.testing.assert_allclose(sl["ДВ"], G6.cepochka6(r["Eplus"], r["Eplus0"], c, False)[0], rtol=1e-14)
    np.testing.assert_allclose(sl["В2 (и ДВ)"], r["Eplus"], rtol=1e-14)
    assert np.abs(sl["ДВ"][dv] / f[dv] - 1).max() > 1e-6 and np.allclose(sl["ДВ"][c["yach"] == 0], f[c["yach"] == 0], rtol=1e-12)  # вне ячеек выходных ДВ не меняет ничего (внутри — строки ДВ и множители после них)
    assert np.abs(sl["Д"] / f - 1).max() > 1e-3 and np.abs(sl["Э+ → A2"] / f - 1).max() > 1e-3  # Д и ансамбль — не пустые слои
    assert np.isfinite(sl["Д"]).all() and (sl["Д"] > 0).all()


def test_mutaciya_bez_dv_ostavlyaet_dv_lovitsya():
    df, cols, dd, r, pul = sint()
    f, r1, c, _ = PVK.cepochka_g6p(df, cols)
    mut = G6.cepochka6(r["Eplus"], r["Eplus0"], c, True)[0]  # «без ДВ» с включённым ДВ — это сама цепочка
    assert not np.allclose(mut, PVK.varianty_sloev(df, cols, f, r1, c)["ДВ"], rtol=1e-6)


def test_vklad_tablica_izvestnyj_otvet_i_znak():
    baza = {("full", 1): dict(m17={"full": 1.0, "full_bez2022": 2.0}, sloi={"Д": {"full": 1.5, "full_bez2022": 2.1}})}
    komp = [dict(per="full", h=1, imya="f_x", m17={"full": 0.99, "full_bez2022": 2.0}), dict(per="full", h=1, imya="f_y", m17={"full": 1.2, "full_bez2022": 2.3}),
            dict(per="full", h=1, imya="группа: только три закрытые", m17={"full": 1.0, "full_bez2022": 2.0})]
    t = PVK.vklad_tablica(baza, komp).set_index(["period", "imya"])
    assert t.loc[("full", "f_x"), "prirashchenie"] == pytest.approx(-0.01) and t.loc[("full", "f_x"), "vyvod"] == "мешает"
    assert t.loc[("full", "f_y"), "vyvod"] == "нужен" and t.loc[("full_bez2022", "f_x"), "vyvod"] == "не влияет"
    assert t.loc[("full", "Д"), "prirashchenie"] == pytest.approx(0.5) and t.loc[("full", "Д"), "vid"] == "sloj" and t.loc[("full", "группа: только три закрытые"), "vid"] == "gruppa"


# ---- σ и проверка сдвига -------------------------------------------------------------------------------------------------------------------------
def ryady_sdvig(utechka: bool, n=500, seed=1) -> tuple:
    """Дневной ln RV — AR(1); h1-ряд: на дату d прогноз завтрашнего RV из RV_d (честный) или сам RV_{d+1} (утечка)."""
    rng, rows = np.random.default_rng(seed), []
    cal = pd.bdate_range("2018-01-01", periods=n)
    for t in ("A", "B", "C"):
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = 0.7 * x[i - 1] + rng.normal(0, 0.5)
        rv = 1e-4 * np.exp(x)
        for i in range(n - 1):
            rows.append((t, cal[i], cal[i + 1], rv[i + 1] if utechka else np.exp(0.7 * x[i]) * 1e-4, rv[i + 1]))
    R = pd.DataFrame(rows, columns=["ticker", "date", "tp", "f", "rv"])
    return SG.sigma_ryad(R), R


def test_sigma_koren_i_otkaz_na_nepolozhitelnom():
    S, R = ryady_sdvig(False)
    np.testing.assert_allclose(S["sigma"].to_numpy() ** 2, S["f"].to_numpy(), rtol=1e-12)
    with pytest.raises(ValueError):
        SG.sigma_ryad(R.assign(f=0.0))


def test_proverka_sdvig_chestnyj_ryad_ok_a_utechka_net():
    S, R = ryady_sdvig(False)
    ok = SG.proverka_sdvig(S, R, 1, "t")
    assert ok["ok"] and ok["argmax_uroven"] == 0 and ok["argmax_prirascheniya"] == 0
    S2, R2 = ryady_sdvig(True)
    bad = SG.proverka_sdvig(S2, R2, 1, "t")  # σ = √RV_{d+1}: корреляция при k = +1 равна 1
    assert not bad["ok"] and bad["argmax_uroven"] == 1 and bad["corr_k+1"] == pytest.approx(1.0, abs=1e-9)


# ---- настоящие ряды Г6п (если есть в копии) -----------------------------------------------------------------------------------------------------
@pytest.mark.skipif(not (KRUG6 / "G6p_full_h1.parquet").exists(), reason="нет рядов Г6п в копии")
def test_ryady2026_zapolnyayut_vtoroj_period(tmp_path):
    """С каталогом рядов Y2026 (здесь — подставной ряд f = HAR-J панели) столбцы второго периода заполняются, σ-ряд дополняется строками 2026 года; без него — пусто."""
    from models_v2.gl3v.gibrid import paket as PK, paket_tabl as PT
    for h in PD.GOR:
        y = pd.read_parquet(PD.PANEL_R / f"PANEL_R_Y2026_h{h}.parquet")
        y = y[y["v_m17"]]
        R = y[["ticker", "date", "tp", "f_harj", "rv"]].rename(columns={"f_harj": "f"}).sort_values(["ticker", "date"])
        R.assign(loss=PD.metr.qlike(R["f"], R["rv"])).to_parquet(PD.fajl_ryada(tmp_path, "G6p", "Y2026", h), index=False)
    D0, D1 = PD.vse_sreza(KRUG6, "G6p"), PD.vse_sreza(KRUG6, "G6p", tmp_path)
    g0, g1 = PT.po_godam(D0), PT.po_godam(D1)
    a, b = (g[(g["period"] == "full2026") & (g["h"] == 1) & (g["god"] == "2026")].iloc[0] for g in (g0, g1))
    assert np.isnan(a["m17_gibrid"]) and a["pometka"] == PT.JDET and np.isfinite(b["m17_gibrid"]) and b["pometka"] == ""
    assert b["m17_gibrid"] == pytest.approx(b["m17_harj"], rel=1e-12)  # подставной ряд = HAR-J: М17 2026 совпадает
    S0, S1 = PK.ryady_sigma(D0, "G6p")[0], PK.ryady_sigma(D1, "G6p")[0]
    assert len(S1[1]) - len(S0[1]) == 442 and S1[1]["date"].max() > pd.Timestamp("2026-01-01") >= S0[1]["date"].max()


@pytest.mark.skipif(not (KRUG6 / "G6p_full_h1.parquet").exists() or not REZ6.exists(), reason="нет рядов Г6п в копии")
def test_g6p_m17_ravna_rez_kruga_i_dolya_1():
    rez = pd.read_csv(REZ6)
    for per in ("full", "T2019"):
        for h in PD.GOR:
            P = PD.zagruzit(h, per, KRUG6, "G6p")
            god = PD.okno_perioda(per)
            t = PM.po_godam(P, "f_gib", god)
            e = float(rez[(rez["pravilo"] == "G6_DV") & (rez["h"] == h) & (rez["period"] == per)]["m17"].iloc[0])
            assert t["m17_okna"].iloc[0] == pytest.approx(e, abs=1e-9) and t["dolya"].sum() == pytest.approx(1.0, abs=1e-12)
            assert PM.po_bumagam(P, "f_gib", god).mean() == pytest.approx(e, abs=1e-9)
