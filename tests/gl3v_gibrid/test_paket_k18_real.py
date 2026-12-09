"""Пакет Z38: цепочки круга 18 на настоящих рядах (если ряды есть в копии). Сходимость М17 трёх цепочек и второго периода с таблицами круга 18 (числа задания, `PERIOD_2026_A.csv`); пересчёт цепочки
из панелей и дивидендных фактов на т2019 против рядов круга 18 до 1e-9 (три горизонта); «без Дс» = Г7д круга 13, «без Др» = Г18д и С18д; смеси слоёв складываются; c слагаемого Др — из слоя ДК h5
(мутация «c своего горизонта» ловится), слагаемое Др до Лп (мутация «после Лп» ловится)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import paket_g7p as P7, paket_k18 as PK, paket_s as PS_, paket_vklad as PVK, pravila_dr as DR
from tests.gl3v_gibrid.test_paket_s import DATA, REG, m17_nezav, otkl_ot_ryada

K18 = DATA / "krug_18/a"
CHISLA = {"G18d": {("full", 1): 0.291950, ("full", 5): 0.562470, ("full", 22): 0.736664, ("T2019", 1): 0.225328, ("T2019", 5): 0.332797, ("T2019", 22): 0.395381},
          "G18r": {("full", 1): 0.291805, ("full", 5): 0.561180, ("full", 22): 0.731311, ("T2019", 1): 0.225328, ("T2019", 5): 0.330005, ("T2019", 22): 0.390252},
          "S18r": {("full", 1): 0.287874, ("full", 5): 0.540465, ("full", 22): 0.680133, ("T2019", 1): 0.223816, ("T2019", 5): 0.324390, ("T2019", 22): 0.387667}}
est = all((K18 / f"{c}_{p}_h{h}.parquet").exists() for c in CHISLA for p in ("full", "T2019", "Y2026", "pul2026_2017_2025") for h in (1, 5, 22)) and (DATA / "krug_13/G7d_T2019_h5.parquet").exists()
pytestmark = pytest.mark.skipif(not est, reason="нет рядов круга 18 в копии")


def ryad(c: str, per: str, h: int, kat=K18) -> pd.DataFrame:
    return pd.read_parquet(kat / f"{c}_{per}_h{h}.parquet")


@lru_cache(maxsize=None)
def baza(c: str, per: str, h: int) -> dict:
    return PVK.zadacha_baza(("baza", c, per, h))


@pytest.mark.parametrize("c", list(CHISLA))
def test_m17_ryadov_kruga_18_ravny_chislam_zadaniya_nezavisimyj_schet(c):
    for (per, h), v in CHISLA[c].items():
        R = ryad(c, per, h)
        assert (m17_nezav(R, 2019, 2019) if per == "T2019" else m17_nezav(R)) == pytest.approx(v, abs=5e-7)


@pytest.mark.parametrize("c", list(CHISLA))
def test_vtoroj_period_ryadov_kruga_sovpadaet_s_period_2026_a_csv(c):
    ref = pd.read_csv(REG / "krug_18/PERIOD_2026_A.csv")
    ref = ref[(ref["ryad"] == c) & (ref["pul"] == "urezannyj")].set_index(["h", "srez"])
    for h in (1, 5, 22):
        a, y = ryad(c, "pul2026_2017_2025", h), ryad(c, "Y2026", h)
        assert m17_nezav(a) == pytest.approx(ref.loc[(h, "2017_2025"), "m17"], abs=1e-9) and len(a) == ref.loc[(h, "2017_2025"), "n_strok"]
        assert m17_nezav(pd.concat([a, y])) == pytest.approx(ref.loc[(h, "2017_2026"), "m17"], abs=1e-9)
        assert m17_nezav(y) == pytest.approx(ref.loc[(h, "2026_yan_fev"), "m17"], abs=1e-9) and len(y) == ref.loc[(h, "2026_yan_fev"), "n_strok"]
        assert y["date"].min() >= pd.Timestamp("2026-01-05") and y["tp"].max() <= pd.Timestamp("2026-02-03")  # только 05.01–03.02.2026


@pytest.mark.parametrize("h", [1, 5, 22])
@pytest.mark.parametrize("c", list(CHISLA))
def test_pereschet_cepochki_na_t2019_ravno_ryadu_kruga_18(c, h):
    b = baza(c, "T2019", h)
    assert otkl_ot_ryada(b, ryad(c, "T2019", h)) < 1e-9
    assert b["m17"]["T2019"] == pytest.approx(CHISLA[c][("T2019", h)], abs=5e-7)


def test_bez_ds_g18d_h5_ravno_ryadu_g7d_kruga_13():
    b = baza("G18d", "T2019", 5)
    assert b["sloi"]["Дс"]["T2019"] == pytest.approx(m17_nezav(ryad("G7d", "T2019", 5, DATA / "krug_13"), 2019, 2019), abs=1e-9)  # без Дс — Г7д
    assert b["sloi"]["Дс"]["T2019"] - b["m17"]["T2019"] > 0.005  # Дс на т2019 h5 помогает (потолок «отбор по full и т2019»)


def test_bez_dr_g18r_i_s18r_na_h22_ravno_ryadam_g18d_i_s18d():
    assert baza("G18r", "T2019", 22)["sloi"]["Др"]["T2019"] == pytest.approx(m17_nezav(ryad("G18d", "T2019", 22), 2019, 2019), abs=1e-9)
    assert baza("S18r", "T2019", 22)["sloi"]["Др"]["T2019"] == pytest.approx(m17_nezav(ryad("S18d", "T2019", 22), 2019, 2019), abs=1e-9)


def test_smesi_sloev_dc_i_dr_skladyvayutsya_na_nastoyashchih_ryadah():
    for c in ("G18r", "S18r"):
        s, m = baza(c, "T2019", 5)["sloi"], baza(c, "T2019", 5)["m17"]["T2019"]
        for sl in ("Дс", "Др"):
            assert (s[f"{sl}: помеченные строки"]["T2019"] - m) + (s[f"{sl}: пересчёт оценок"]["T2019"] - m) == pytest.approx(s[sl]["T2019"] - m, abs=1e-12)


def test_c_slagaemogo_dr_iz_sloya_dk_h5_a_ne_svoego_gorizonta():
    df, cols = PK.dannye(22, "T2019")
    ct = PK.ctab_h5("T2019", True)
    np.testing.assert_array_equal(df["dr_c"].to_numpy(), DR.c_stroki(df["date"], ct))
    assert len(ct) > 12 and ct.nunique() > 1
    keys = df[["ticker", "date", "tp", "rv"]]
    assert otkl_ot_ryada(dict(keys=keys, f=PK.cepochka(df, cols, 22, "G18r")[0]), ryad("G18r", "T2019", 22)) < 1e-9
    own = DR.c_po_mesyacam(df["date"], P7.cepochka(df, cols)[3]["dk_c"])  # c слоя ДК своего горизонта (h22: гэпов нет — c ≡ 1)
    assert not np.allclose(DR.c_stroki(df["date"], own), df["dr_c"].to_numpy())
    mut = df.assign(dr_c=DR.c_stroki(df["date"], own))  # мутация: c своего горизонта
    assert otkl_ot_ryada(dict(keys=keys, f=PK.cepochka(mut, cols, 22, "G18r")[0]), ryad("G18r", "T2019", 22)) > 1e-6


def test_mutaciya_slagaemoe_dr_posle_lp_lovitsya_na_nastoyashchih_ryadah(monkeypatch):
    orig = PS_.sloi_s

    def posle(E, E0, c, s2, sost, yadro=PS_.yadro_osnova, term=None):  # мутация: слагаемое прибавляется после Лп
        f, ex = orig(E, E0, c, s2, sost, yadro)
        return (f if term is None else f + np.asarray(term, float)), ex

    monkeypatch.setattr(PS_, "sloi_s", posle)
    df, cols = PK.dannye(22, "T2019")
    f = PK.cepochka(df, cols, 22, "S18r")[0]
    assert otkl_ot_ryada(dict(keys=df[["ticker", "date", "tp", "rv"]], f=f), ryad("S18r", "T2019", 22)) > 1e-6


@pytest.mark.parametrize("c", list(CHISLA))
def test_pereschet_vtorogo_perioda_h1_ravno_period_2026_a(c):
    b = baza(c, "Y2026", 1)
    ref = pd.read_csv(REG / "krug_18/PERIOD_2026_A.csv")
    ref = ref[(ref["ryad"] == c) & (ref["pul"] == "urezannyj") & (ref["h"] == 1)].set_index("srez")["m17"]
    assert b["m17"]["full2026"] == pytest.approx(ref["2017_2026"], abs=1e-9) and b["m17"]["2026_yan_fev"] == pytest.approx(ref["2026_yan_fev"], abs=1e-9)
