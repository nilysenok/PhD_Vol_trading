"""Ц17г: вес по прошлому ATR `c_ves_atr` (C_KONTRAKT_DOP5.md, раздел 3). Синтетика: по одному бару в день, 8 дней.

Мутации (в копии каталога, C_DIAP_SKRIPTY): ATR с днём входа; закрытие дня входа в знаменателе; вес по дню выхода;
среднее по всем бумагам при неопределённых; нормировка без деления на razmer.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import c_ves_atr as VA  # noqa: E402

DNI = pd.date_range("2021-03-01", periods=8, freq="D")


def lenta(close, half, start=0):
    """Бары с дня `start`: open = close, high/low = close ± half (по дню)."""
    c, h = np.asarray(close, float), np.asarray(half, float)
    vr = DNI[start:] + pd.Timedelta(hours=10)
    n = np.arange(start, len(DNI))
    return pd.DataFrame({"vremya": vr, "den": DNI[start:], "open": c, "high": c + h, "low": c - h, "close": c,
                         "volume": 1.0, "i_setki": n, "i_dnya": n})


def rynok(**bary):
    return {"bumagi": sorted(bary), "bary": bary, "setka": DNI + pd.Timedelta(hours=10), "dni": DNI}


def dva(half_a=1.0):
    return rynok(A=lenta([100.0] * 8, half_a), B=lenta([100.0] * 8, 2.0))


VES = {"dnej": 2, "predel": None}


def test_ruchnoj_primer_tr_a_w_srednee_w_ravno_edinice():
    w = VA.vesa(dva(), VES)
    # TR: A = 2, B = 4; a = 0,02 / 0,04 с дня idx 2 → вес со дня idx 3; u = 50 / 25; среднее 37,5
    assert w.shape == (8, 2)
    np.testing.assert_allclose(w.iloc[3:]["A"], 50 / 37.5)
    np.testing.assert_allclose(w.iloc[3:]["B"], 25 / 37.5)
    np.testing.assert_allclose(w.mean(axis=1), 1.0)
    assert (w.iloc[:3] == 1.0).all().all()   # нехватка истории (≥ dnej+1 = 3 дня строго раньше D): нейтральный вес


def test_nehvatka_istorii_odnoj_bumagi_ves_1_srednee_po_opredelennym():
    r = rynok(A=lenta([100.0] * 8, 1.0), B=lenta([100.0] * 8, 2.0), C=lenta([100.0] * 6, 3.0, start=2))
    w = VA.vesa(r, VES)
    # C: 3 дня (idx 2…4) → a с D = idx 5. На D = 3, 4: C без a → вес 1, среднее u — только по A и B
    for d in (3, 4):
        assert w["C"].iloc[d] == 1.0
        np.testing.assert_allclose(w["A"].iloc[d], 50 / 37.5)
        np.testing.assert_allclose(w["B"].iloc[d], 25 / 37.5)
    # на D = 5 определены все три: u = 50, 25, 100/6·... (a = 6/100 → u = 16,67)
    u = np.array([50.0, 25.0, 1 / 0.06])
    np.testing.assert_allclose(w.iloc[5].to_numpy(), u / u.mean())


def test_predel_srezaet_posle_normirovki_bez_povtornoj():
    w = VA.vesa(dva(), {"dnej": 2, "predel": 1.1})
    np.testing.assert_allclose(w.iloc[3:]["A"], 1.1)
    np.testing.assert_allclose(w.iloc[3:]["B"], 25 / 37.5)


def test_porcha_barov_dnya_vhoda_i_pozzhe_ne_menyaet_ves():
    half = [1.0] * 8
    for d0 in (4, 5):
        r0 = rynok(A=lenta([100.0] * 8, half), B=lenta([100.0] * 8, 2.0))
        isp = r0["bary"]["A"].copy()
        isp.loc[isp["den"] >= DNI[d0], ["high", "low", "close", "open"]] *= 3.0
        isp.loc[isp["den"] >= DNI[d0], "low"] *= 0.1
        r1 = rynok(A=isp, B=r0["bary"]["B"])
        np.testing.assert_allclose(VA.vesa(r1, VES).iloc[:d0 + 1].to_numpy(), VA.vesa(r0, VES).iloc[:d0 + 1].to_numpy())


def test_ves_postoyan_vnutri_otrezka_i_raven_vesu_dnya_pervogo_bara():
    half = [1, 1, 1, 1, 1, 3, 3, 3]   # TR растёт с idx 5 → вес дня D = 4 и дня D = 7 различаются
    r = rynok(A=lenta([100.0] * 8, half), B=lenta([100.0] * 8, 2.0))
    w = VA.vesa(r, VES)
    assert abs(w["A"].iloc[4] - w["A"].iloc[7]) > 0.05
    poz = {"A": np.array([0, 0, 0, 0, 1.0, 1, 1, 1]), "B": np.zeros(8)}
    out = VA.primenit(r, poz, VES, 1.0)
    np.testing.assert_allclose(out["A"][4:], w["A"].iloc[4])
    assert not out["A"][:4].any() and not out["B"].any()


def test_dva_otrezka_kazhdyj_so_svoim_vesom_vyhod_i_vhod_posle_pauzy():
    half = [1, 1, 1, 1, 1, 3, 3, 3]
    r = rynok(A=lenta([100.0] * 8, half), B=lenta([100.0] * 8, 2.0))
    w = VA.vesa(r, VES)["A"].to_numpy()
    out = VA.primenit(r, {"A": np.array([0, 0, 0, 1.0, 0, 0, 1, 1]), "B": np.zeros(8)}, VES, 1.0)["A"]
    np.testing.assert_allclose(out, [0, 0, 0, w[3], 0, 0, w[6], w[6]])


def test_normirovka_sigma_bolshe_17_i_linejnost_po_razmer():
    r = dva()
    poz = np.array([0, 0, 0, 17.0, 17, 17, 0, 0])   # как top_n = 1: G = 17·w_A = 22,67 > 17
    ref = VA.primenit(r, {"A": poz, "B": np.zeros(8)}, VES, 1.0)["A"]
    np.testing.assert_allclose(ref[3:6], 17.0)            # позиция урезана ровно до 17
    pol = VA.primenit(r, {"A": 0.5 * poz, "B": np.zeros(8)}, VES, 0.5)["A"]
    np.testing.assert_allclose(pol, 0.5 * ref, atol=1e-12)  # razmer = 0,5 — те же моменты, позиции × 0,5


def test_bez_prevysheniya_normirovki_net_i_sigma_ves_ne_menyaet_plecho():
    r = dva()
    out = VA.primenit(r, {"A": np.array([0, 0, 0, 1.0, 1, 1, 0, 0]), "B": np.array([0, 0, 0, 1.0, 1, 1, 0, 0])}, VES, 1.0)
    np.testing.assert_allclose(out["A"][3:6] + out["B"][3:6], 2.0)   # w_A + w_B = 2: Σ веса не меняется


def test_ishodnye_pozicii_ne_menyayutsya():
    r = dva()
    poz = {"A": np.array([0, 0, 0, 1.0, 1, 1, 0, 0]), "B": np.zeros(8)}
    VA.primenit(r, poz, VES, 1.0)
    assert list(poz["A"]) == [0, 0, 0, 1, 1, 1, 0, 0]


def test_sdvig_znaka_ne_prohodit_neopredelennyj_atr_nulevoj_a_ves_1():
    r = rynok(A=lenta([100.0] * 8, 0.0), B=lenta([100.0] * 8, 2.0))   # TR = 0 → a = 0 → не определено
    w = VA.vesa(r, VES)
    assert (w["A"] == 1.0).all() and np.allclose(w["B"], 1.0)   # среднее u — только по B → w_B = 1
