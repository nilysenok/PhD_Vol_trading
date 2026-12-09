"""Круг 16, часть Б (Z28, К19): настоящие ряды. «Прогноз на d не меняется при подмене всех rv со строк tp > d, признаков, рядов пула, закрытий, событий и ряда h1 со строк date > d» для всех вариантов (Пу, Осу, ДКм, их контролей и цепочки из трёх слоёв)
на h5 и h22 в трёх датах: 13.09.2019, 24.01.2022, 15.04.2025; слои, усечение и подмена действуют на проверяемых строках (`aktiven_* = 1`); Г7д варианта совпадает с рядом круга 13;
мутации (а) квантиль по всей выборке и (г) множитель со строками tp > d ловятся на настоящих рядах."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import div_dop as DD, krug3_g3 as K3, krug7_g7 as G7, krug14_g14 as G14, krug16_b as G, pravila_ps as PPS, pravila_use as U


@pytest.fixture(scope="module")
def ktx():
    return DD.kontekst()


@pytest.fixture(scope="module")
def H():
    return G14.istochnik_h1("full")


def srez(h, d):
    a, b = G.DATY_UTECHKI[d]
    df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), "full")
    return df[(df["date"] >= a) & (df["date"] <= b)].reset_index(drop=True), cols


@pytest.mark.parametrize("h", [5, 22])
@pytest.mark.parametrize("d", list(G.DATY_UTECHKI))
def test_utechka_nastoyashchie_ryady_prognoz_na_d_ne_menyaetsya(ktx, H, d, h):
    df, cols = srez(h, d)
    r = G.utechka(df, cols, ktx, H, (d,), h)
    assert r["utechka"] == 0.0
    assert {k: v for k, v in r.items() if k.startswith("aktiven")} == {k: 1.0 for k in r if k.startswith("aktiven")}  # слои, усечение и подмена не вхолостую


def test_g7d_variant_sovpadaet_s_ryadom_kruga_13_i_sloi_menyayut_ryad(ktx, H):
    df, cols = srez(5, "2019-09-13")
    df = df[df["date"] <= "2019-06-28"].reset_index(drop=True)
    a = G.schitat_panel(5, df, cols, ktx, H)["P"]
    old = pd.read_parquet(G14.K13_D / "G7d_full_h5.parquet")
    old = old[old["date"] <= "2019-06-28"].reset_index(drop=True)
    assert (old["ticker"].to_numpy() == a["ticker"].to_numpy()).all() and (old["date"].to_numpy() == a["date"].to_numpy()).all()
    assert np.abs(a["f_G7d"].to_numpy() / old["f"].to_numpy() - 1).max() < 1e-9
    for v in ("G16b_Pu", "G16b_Osu", "G16b_DKm"):
        assert np.abs(a[f"f_{v}"] / a["f_G7d"] - 1).max() > 1e-6
    assert (a["pu_m"] <= a["pu_m0"] + 1e-12).sum() > 0.9 * len(a)  # усечение выбросов вверх ведёт множитель вниз (не строго для строк без ячейки: там оба 1)


def test_mutaciya_a_kvantil_po_vsej_vyborke_lovitsya_na_nastoyashchih_ryadah(ktx, H, monkeypatch):
    df, cols = srez(5, "2022-01-24")
    assert G.utechka(df, cols, ktx, H, ("2022-01-24",), 5)["utechka"] == 0.0
    with monkeypatch.context() as mp:
        mp.setattr(U, "chislo_dlya_kvantilya", lambda tp_sorted, d0: len(tp_sorted))
        assert G.utechka(df, cols, ktx, H, ("2022-01-24",), 5)["utechka"] > 0


def test_mutaciya_g_mnozhitel_so_strokami_tp_bolshe_d_lovitsya_na_nastoyashchih_ryadah(ktx, H, monkeypatch):
    df, cols = srez(5, "2022-01-24")
    with monkeypatch.context() as mp:
        mp.setattr(PPS, "data_ocenki", lambda D: pd.Series(np.asarray(D, "datetime64[ns]")).groupby(np.asarray(D, "datetime64[ns]").astype("datetime64[M]")).transform("last").to_numpy("datetime64[ns]"))
        assert G.utechka(df, cols, ktx, H, ("2022-01-24",), 5)["utechka"] > 0
