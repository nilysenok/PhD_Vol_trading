"""Круг 17, часть А (Z33, К20): настоящие ряды. На фактах ОДНОГО первого прохода Г17д, Г17р, С17д, С17р побитно равны рядам круга 16 (Г16д, Г16р, С16д, С16р) на h5 и h22 (тест 2019) — обёртка сведения ничего не меняет;
при пустом наборе фактов Г17д = Г7д, Г17р = Г7д, С17р = С17д; С17д = `cepochka_s.cepochka15`; известные строки: Дс в обе стороны (MOEX 13.05.2019 становится известным, PHOR 03.10.2022 перестаёт быть известным)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.gibrid import krug16_a as G, krug16_a_utechka as U, krug17_a as A


def test_pervyj_prohod_h5_pobitovo_raven_krugu_16():
    r = A.pervyj_prohod(5)
    assert r == {"G16d_h5": 0.0, "G16r_h5": 0.0, "S16d_h5": 0.0, "S16r_h5": 0.0}


def test_pervyj_prohod_h22_pobitovo_raven_krugu_16():
    r = A.pervyj_prohod(22)
    assert r == {"G16d_h22": 0.0, "G16r_h22": 0.0, "S16d_h22": 0.0, "S16r_h22": 0.0}  # слагаемое Др на h22 берёт c слоя ДК h5 того же среза


def test_pustoj_nabor_i_cepochka_s_sovpadayut_pobitovo():
    assert A.pustoj_nabor() == 0.0 and A.sverka_s() == 0.0


def test_ds_v_obe_storony_na_nastoyashchih_ryadah_h5():
    ktx = A.kontekst17()
    df, cols = U.srez(5, "2019-04-01", "2019-05-31")
    P = G.panel(A.schitat_h(5, df, cols, ktx))
    r = P[(P["ticker"] == "MOEX") & (P["date"] == "2019-05-03")].iloc[0]  # решение по дивидендам 2019 опубликовано 25.04.2019 в 18:29 — известно с 26.04; по строгому правилу — только с 04.05
    assert (r["div_o_gap_tp"], r["div_s_gap_tp"]) == (0.0, 1.0) and r["f_G17d"] > r["f_G7d"] and r["tp"] == pd.Timestamp("2019-05-13")
    df, cols = U.srez(5, "2022-09-01", "2022-10-31")
    P = G.panel(A.schitat_h(5, df, cols, ktx))
    r = P[(P["ticker"] == "PHOR") & (P["date"] == "2022-09-23")].iloc[0]  # решение 23.09.2022 в 18:07 (после 18:00) — известно с 24.09, по строгому правилу было известно с 23.09
    assert (r["div_o_gap_tp"], r["div_s_gap_tp"]) == (1.0, 0.0) and r["f_G17d"] < r["f_G7d"]


def test_sloj_dr_dejstvuet_tolko_do_izvestnosti_resheniya_i_ne_bolshe_dvuh_vyplat():
    ktx = A.kontekst17()
    df, cols = U.srez(5, "2019-04-01", "2019-05-31")
    P = G.panel(A.schitat_h(5, df, cols, ktx))
    dr = P[P["dr_term"] > 0]
    assert (np.abs(P["f_G17r"] - P["f_G17d"] - P["dr_term"]) < 1e-15).all() and (P.loc[P["dr_term"] == 0, "f_G17r"] == P.loc[P["dr_term"] == 0, "f_G17d"]).all()
    assert (dr["dr_phat"] > 0).all() and (dr["dr_phat"] < 1).all() and (dr["dr_n_ev"] <= 2).all()
