"""Пакет Z26: цепочки Г7д и С. Известные ответы на синтетике (слои Лп и Рс, слои без одного, порядок слоёв), мутации «Лп по ошибкам Г7д вместо цепочки с Рс» и «Рс на горизонте без Рс»,
сходимость М17 обеих цепочек и второго периода с таблицами кругов 13 и 15 на настоящих рядах (если ряды есть в копии), состав С = выбор правила С круга 15."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug7_g7 as G, paket_g7p as P7, paket_s as PS_, paket_vklad as PVK, pravila_l as PL, pravila_lp as LP, pravila_rs as PS
from tests.gl3v_gibrid.test_krug5_g5 import sint_df

REPO = Path(__file__).resolve().parents[2]
DATA, REG = REPO / "data/regen/gl3v_gibrid", REPO / "docs/plany/gibrid"
KRUG = {"G7d": ("krug_13", DATA / "krug_13"), "S": ("krug_15", DATA / "krug_15")}
CHISLA = {"G7d": {("full", 1): 0.291806, ("full", 5): 0.563207, ("full", 22): 0.736664, ("T2019", 1): 0.225328, ("T2019", 5): 0.340976, ("T2019", 22): 0.395381},
          "S": {("full", 1): 0.287874, ("full", 5): 0.542825, ("full", 22): 0.683335, ("T2019", 1): 0.223816, ("T2019", 5): 0.335545, ("T2019", 22): 0.392105}}
est = all((KRUG[c][1] / f"{c}_{p}_h{h}.parquet").exists() for c in KRUG for p in ("full", "T2019", "Y2026", "pul2026_2017_2025") for h in (1, 5, 22)) and (DATA / "panel_r7/PANEL_R7_Y2026_h1.parquet").exists()


def ryad(c: str, per: str, h: int) -> pd.DataFrame:
    return pd.read_parquet(KRUG[c][1] / f"{c}_{per}_h{h}.parquet")


def otkl_ot_ryada(b: dict, R: pd.DataFrame) -> float:
    """Макс. отн. |Δf| пересчёта цепочки (`zadacha_baza`) против ряда круга по ключу (ticker, date); лента пересчёта шире ряда (история теста 2019), все строки ряда обязаны найтись."""
    m = b["keys"].assign(f=np.asarray(b["f"], float)).merge(R, on=["ticker", "date"], suffixes=("", "_r"))
    return float(np.abs(m["f"] / m["f_r"] - 1).max()) if len(m) == len(R) else float("inf")


def m17_nezav(R: pd.DataFrame, y0: int = 0, y1: int = 9999) -> float:
    """Независимый М17 прямо из файла ряда: QLIKE = r − ln r − 1, r = rv/f; среднее по бумагам среднего потери бумаги; окно — год даты прогноза."""
    R = R[(R["date"].dt.year >= y0) & (R["date"].dt.year <= y1)]
    r = R["rv"].to_numpy(float) / R["f"].to_numpy(float)
    return float(pd.Series(r - np.log(r) - 1).groupby(R["ticker"].to_numpy()).mean().mean())


@lru_cache(maxsize=None)
def sint():
    """Синтетика: лента, пул, результат ансамбля `DV.pravila` и контекст слоёв (без слоёв Рс и Лп — их считает каждый тест, при нужном режиме Рс)."""
    df, cols, _ = sint_df()
    f, r, c, ek = P7.cepochka(df, cols)
    return df, cols, r, c


@pytest.fixture
def rs_gamma_1(monkeypatch):
    """Рс при принудительной γ = 1 (на синтетике оценка γ может дать 0 и слой был бы пуст): подмена `pravila_rs.sloj_rs` на время теста."""
    orig = PS.sloj_rs
    monkeypatch.setattr(PS, "sloj_rs", lambda date, tp, rv, tid, E, E0, s2, sdvig=0, gamma=None: orig(date, tp, rv, tid, E, E0, s2, sdvig, np.ones(len(PL.kalendar(date, tp)[0]))))


# ---- слои Лп и Рс: известные ответы ----------------------------------------------------------------------------------------------------------
def test_sloi_s_bez_sloev_ravno_g7d_a_lp_umnozhaet_gotovyj_prognoz(rs_gamma_1):
    df, cols, r, c = sint()
    tid, date, tp, rv = c["a"]
    s2 = PS.s2_ryada(df)
    f0, e0 = PS_.sloi_s(r["Eplus"], r["Eplus0"], c, s2, ())
    np.testing.assert_allclose(f0, P7.cepochka(df, cols)[0], rtol=1e-12)  # без слоёв — цепочка Г7д
    f1, e1 = PS_.sloi_s(r["Eplus"], r["Eplus0"], c, s2, ("Lp",))
    m = LP.mnozhiteli_lp(date, tp, rv, f0, 0)["m"]
    np.testing.assert_allclose(f1, f0 * m, rtol=1e-12)  # Лп — множитель готового прогноза, последним
    assert (np.abs(m - 1) > 1e-6).any() and (m[:50] == 1).all()  # слой действует, до накопления дат m = 1


def test_sloj_rs_menyaet_vhod_yadra_ne_g2_i_lp_po_oshibkam_cepochki_posle_rs(rs_gamma_1):
    df, cols, r, c = sint()
    tid, date, tp, rv = c["a"]
    s2 = PS.s2_ryada(df)
    L = PS.sloj_rs(date, tp, rv, tid, r["Eplus"], r["Eplus0"], s2)
    f2, e2 = PS_.sloi_s(r["Eplus"], r["Eplus0"], c, s2, ("Rs", "Lp"))
    np.testing.assert_allclose(e2["E_rs"], L["E"], rtol=1e-12)
    np.testing.assert_allclose(e2["E0_rs"], L["E0"], rtol=1e-12)
    assert (np.abs(e2["E0_rs"] / r["Eplus0"] - 1) > 1e-6).any()  # слой действует
    f_rs = G.cepochka7(L["E"], L["E0"], c, 1, 1)[0]
    np.testing.assert_allclose(e2["f_do_lp"], f_rs, rtol=1e-12)
    np.testing.assert_allclose(f2, f_rs * LP.mnozhiteli_lp(date, tp, rv, f_rs, 0)["m"], rtol=1e-12)  # Лп — по ошибкам цепочки после Рс


def test_mutaciya_lp_po_oshibkam_g7d_vmesto_cepochki_s_rs_lovitsya(rs_gamma_1):
    df, cols, r, c = sint()
    tid, date, tp, rv = c["a"]
    f_g7d = G.cepochka7(r["Eplus"], r["Eplus0"], c, 1, 1)[0]
    L = PS.sloj_rs(date, tp, rv, tid, r["Eplus"], r["Eplus0"], PS.s2_ryada(df))
    f_rs = G.cepochka7(L["E"], L["E0"], c, 1, 1)[0]
    mut = f_rs * LP.mnozhiteli_lp(date, tp, rv, f_g7d, 0)["m"]  # мутация: ошибки Лп берутся у Г7д
    honest = PS_.sloi_s(r["Eplus"], r["Eplus0"], c, PS.s2_ryada(df), ("Rs", "Lp"))[0]
    assert np.abs(mut / honest - 1).max() > 1e-4  # тест различает порядок слоёв


def test_varianty_sloev_s_lp_i_rs_bez_sloya_i_ne_vhodit(rs_gamma_1):
    df, cols, *_ = sint()
    f, r, c, ex = PS_.cepochka(df, cols, 22)
    sl = PS_.varianty_sloev(df, cols, f, r, c, ex, 22)
    assert list(sl) == list(PS_.SLOI) and all(np.isfinite(v).all() and (v > 0).all() for v in sl.values())
    s2 = PS.s2_ryada(df)
    np.testing.assert_allclose(sl["Лп"], PS_.sloi_s(r["Eplus"], r["Eplus0"], c, s2, ("Rs",))[0], rtol=1e-12)  # цепочка без Лп
    np.testing.assert_allclose(sl["Рс"], PS_.sloi_s(r["Eplus"], r["Eplus0"], c, s2, ("Lp",))[0], rtol=1e-12)  # цепочка без Рс
    assert np.abs(sl["Рс"] / f - 1).max() > 1e-4 and np.abs(sl["Лп"] / f - 1).max() > 1e-4
    f1, r1, c1, e1 = PS_.cepochka(df, cols, 1)
    np.testing.assert_allclose(PS_.varianty_sloev(df, cols, f1, r1, c1, e1, 1)["Рс"], f1, rtol=1e-12)  # на h1 Рс в цепочке нет — «без Рс» = сама цепочка
    assert PS_.ne_vhodit(1) == ("Рс",) and PS_.ne_vhodit(5) == ("Рс",) and PS_.ne_vhodit(22) == ()


def test_mutaciya_rs_na_gorizonte_bez_rs_lovitsya(rs_gamma_1):
    df, cols, *_ = sint()
    honest = PS_.cepochka(df, cols, 1)[0]
    mut = PS_.cepochka(df, cols, 22)[0]  # мутация: Рс на горизонте, где его нет в составе
    assert np.abs(mut / honest - 1).max() > 1e-4


def test_mnozhiteli_s_mesyacy_lp_i_rs_izvestnyj_otvet(rs_gamma_1):
    df, cols, *_ = sint()
    f, r, c, ex = PS_.cepochka(df, cols, 22)
    t = PS_.mnozhiteli(df, c, r, ex, 22)
    x = t[t["imya"] == "Лп: множитель"]
    sr = x[x["komponenta"].str.contains("среднее")].set_index("klyuch")
    mes = pd.DatetimeIndex(df["date"]).strftime("%Y-%m")
    assert sr.loc["2019-06", "znachenie"] == pytest.approx(float(np.asarray(ex["lp_m"])[mes == "2019-06"].mean()), rel=1e-12)
    assert sr.loc["2019-06", "n"] == int((mes == "2019-06").sum())
    g = t[t["imya"] == "Рс: коэффициент γ"].set_index("klyuch")
    assert (g["znachenie"] == 1.0).all()  # γ принудительно 1 во всех месяцах
    assert {"ДК: коэффициент c"} <= set(t["imya"])


# ---- состав С и данные Г7д --------------------------------------------------------------------------------------------------------------------
def test_sostav_s_ravno_vyboru_pravila_s_kruga_15():
    s = pd.read_csv(REG / "krug_15/SOCHETANIYA.csv")
    vyb = {int(r.h): tuple({"Рс": "Rs", "Лп": "Lp", "Ог": "Og"}[x.strip()] for x in r.sochetanie.split("+")) for r in s[s["vybrano"] == "да"].itertuples()}
    assert vyb == PS_.SOSTAV


# ---- настоящие ряды: сходимость с таблицами кругов 13 и 15 --------------------------------------------------------------------------------------
@pytest.mark.skipif(not est, reason="нет рядов кругов 13 и 15 в копии")
@pytest.mark.parametrize("c", ["G7d", "S"])
def test_m17_ryadov_kruga_ravny_chislam_zadaniya_nezavisimyj_schet(c):
    for (per, h), v in CHISLA[c].items():
        R = ryad(c, per, h)
        x = m17_nezav(R, 2019, 2019) if per == "T2019" else m17_nezav(R)
        assert x == pytest.approx(v, abs=5e-7)


@pytest.mark.skipif(not est, reason="нет рядов кругов 13 и 15 в копии")
@pytest.mark.parametrize("c", ["G7d", "S"])
def test_vtoroj_period_ryadov_kruga_sovpadaet_s_period_2026_csv(c):
    ref = pd.read_csv(REG / KRUG[c][0] / "PERIOD_2026.csv")
    ref = ref[(ref["ryad"] == c) & (ref["pul"] == "urezannyj")].set_index(["h", "srez"])
    for h in (1, 5, 22):
        a, y = ryad(c, "pul2026_2017_2025", h), ryad(c, "Y2026", h)
        assert m17_nezav(a) == pytest.approx(ref.loc[(h, "2017_2025"), "m17"], abs=1e-9) and len(a) == ref.loc[(h, "2017_2025"), "n_strok"]
        assert m17_nezav(pd.concat([a, y])) == pytest.approx(ref.loc[(h, "2017_2026"), "m17"], abs=1e-9)
        assert m17_nezav(y) == pytest.approx(ref.loc[(h, "2026_yan_fev"), "m17"], abs=1e-9) and len(y) == ref.loc[(h, "2026_yan_fev"), "n_strok"]
        assert y["date"].min() >= pd.Timestamp("2026-01-05") and y["tp"].max() <= pd.Timestamp("2026-02-03")  # только 05.01–03.02.2026


@pytest.mark.skipif(not est, reason="нет рядов кругов 13 и 15 в копии")
@pytest.mark.parametrize("c", ["G7d", "S"])
def test_pereschet_cepochki_na_t2019_ravno_ryadu_kruga(c):
    for h in (1, 5, 22):
        b = PVK.zadacha_baza(("baza", c, "T2019", h))
        assert otkl_ot_ryada(b, ryad(c, "T2019", h)) < 1e-9
        assert b["m17"]["T2019"] == pytest.approx(CHISLA[c][("T2019", h)], abs=5e-7)


@pytest.mark.skipif(not est, reason="нет рядов кругов 13 и 15 в копии")
def test_mutaciya_sostava_h22_bez_rs_lovitsya_na_nastoyashchih_ryadah(monkeypatch):
    R = ryad("S", "T2019", 22)
    assert otkl_ot_ryada(PVK.zadacha_baza(("baza", "S", "T2019", 22)), R) < 1e-9
    monkeypatch.setitem(PS_.SOSTAV, 22, ("Lp",))  # мутация: состав h22 без Рс
    assert otkl_ot_ryada(PVK.zadacha_baza(("baza", "S", "T2019", 22)), R) > 1e-6  # сверка с рядом круга различает состав


@pytest.mark.skipif(not est, reason="нет рядов кругов 13 и 15 в копии")
@pytest.mark.parametrize("c", ["G7d", "S"])
def test_pereschet_vtorogo_perioda_h1_ravno_period_2026_kruga(c):
    b = PVK.zadacha_baza(("baza", c, "Y2026", 1))
    ref = pd.read_csv(REG / KRUG[c][0] / "PERIOD_2026.csv")
    ref = ref[(ref["ryad"] == c) & (ref["pul"] == "urezannyj") & (ref["h"] == 1)].set_index("srez")["m17"]
    assert b["m17"]["full2026"] == pytest.approx(ref["2017_2026"], abs=1e-9) and b["m17"]["2026_yan_fev"] == pytest.approx(ref["2026_yan_fev"], abs=1e-9)
