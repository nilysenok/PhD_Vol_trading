"""Круг 16, часть А (Z29, К19): утечка на настоящих рядах, дата 30.11.2022 (до гэпа LKOH 20.12.2022) и известный ответ Др на строке LKOH: рекомендации 28.10 (537) и 02.11 (256) известны, решение собрания — с 11.12; исходов к 18.11.2022 одиннадцать, все «утверждены» → p̂ = 12/13; g = ln(1 − 793/P_d).
«Прогноз на d не меняется при подмене всех rv со строк tp > d, признаков, рядов пула, закрытий, событий и фактов, не известных на d» для всех вариантов на h5 и h22."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug16_a as G, krug16_a_utechka as U

T = pd.Timestamp


def test_utechka_2022_i_dr_lkoh_izvestnyj_otvet():
    ktx = G.kontekst16()
    dfs, cols = U.okno("2022-11-30")
    r = U.utechka(dfs, cols, ktx, "2022-11-30")
    assert r["utechka"] == 0.0
    assert {k: v for k, v in r.items() if k.startswith("aktiven")} == {k: 1.0 for k in r if k.startswith("aktiven")}
    a = U.prognozy(dfs, cols, ktx)
    d, e = a[22]["d"], a[22]["ekstra"]
    i = np.flatnonzero((d["ticker"] == "LKOH") & (d["tp"] == T("2022-12-20")) & (e["dr_term"] > 0))
    assert len(i) == 1 and d["date"].iloc[i[0]] == T("2022-11-18")
    pd_ = float(ktx["close"].query("ticker == 'LKOH' and date == '2022-11-18'")["close"].iloc[0])
    c, g2 = a[5]["ctab"]["b"][(2022, 11)], np.log1p(-793.0 / pd_) ** 2
    assert e["dr_phat"][i[0]] == pytest.approx(12 / 13) and e["dr_n_ev"][i[0]] == 2 and e["dr_g2"][i[0]] == pytest.approx(g2)
    assert e["dr_term"][i[0]] == pytest.approx(12 / 13 * c * g2, rel=1e-12)
