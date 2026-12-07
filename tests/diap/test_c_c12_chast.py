"""Ц17г: частичный выход `c_chast` (C_KONTRAKT_DOP5.md, раздел 5). Синтетика: бары open/close/atr; цель 0,5·ATR при ATR = 2 — 1,0 от входа.

Мутации (в копии каталога, C_DIAP_SKRIPTY): закрытие на баре t (а не с t+1); ATR текущего дня вместо дня входа;
доля как остаток (× dolya); повторное срабатывание.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import c_chast as CH  # noqa: E402
import c_posle as P  # noqa: E402

KOM = 0.0005


def bary(close, o=None, atr=2.0):
    c = np.asarray(close, float)
    return pd.DataFrame({"open": np.full(len(c), 100.0) if o is None else np.asarray(o, float), "close": c,
                         "atr": np.broadcast_to(np.asarray(atr, float), len(c)).copy()})


def test_cel_na_zakrytii_t_dolya_uhodit_s_t_plyus_1_komissiya_na_t_plyus_1():
    p = CH.chast(bary([100, 100.5, 101.5, 102, 102, 100]), np.array([1.0, 1, 1, 1, 1, 0]), 0.5, 0.3)
    np.testing.assert_allclose(p, [1, 1, 1, 0.7, 0.7, 0])   # цель на баре 2 (101,5 ≥ 101): бар 2 прежний, доля уходит с бара 3
    dp = np.abs(np.diff(p, prepend=0.0))
    assert dp[3] * KOM == pytest.approx(0.3 * KOM, abs=1e-15) and dp[2] == 0.0   # комиссия 0,0005·|Δpoz| — на баре t+1, не на t


def test_rovno_cel_srabatyvaet_a_chut_nizhe_net():
    z = np.array([1.0, 1, 1, 0])
    np.testing.assert_allclose(CH.chast(bary([100, 100, 101, 100]), z, 0.5, 0.3), [1, 1, 1, 0])  # t = L → ничего (см. ниже)
    np.testing.assert_allclose(CH.chast(bary([100, 101, 100, 100]), z, 0.5, 0.3), [1, 1, 0.7, 0])  # ровно 101,0 — срабатывает
    np.testing.assert_allclose(CH.chast(bary([100, 100.99, 100.99, 100]), z, 0.5, 0.3), [1, 1, 1, 0])


def test_t_ravno_L_nichego_ne_menyaetsya():
    p = CH.chast(bary([100, 100, 105, 100]), np.array([1.0, 1, 1, 0]), 0.5, 0.3)
    np.testing.assert_allclose(p, [1, 1, 1, 0])


def test_odin_raz_na_otrezok_posle_srabatyvaniya_ostatok_ne_rezhetsya_snova():
    p = CH.chast(bary([100, 102, 103, 104, 105, 106]), np.array([1.0] * 6), 0.5, 0.3)
    np.testing.assert_allclose(p, [1, 1, 0.7, 0.7, 0.7, 0.7])   # цель на баре 1 → доля с бара 2


def test_korotkaya_zerkalno():
    p = CH.chast(bary([100, 99.5, 98.9, 98, 98]), np.array([-1.0, -1, -1, -1, 0]), 0.5, 0.3)
    np.testing.assert_allclose(p, [-1, -1, -1, -0.7, 0])
    p2 = CH.chast(bary([100, 101, 102, 103, 100]), np.array([-1.0, -1, -1, -1, 0]), 0.5, 0.3)   # против шорта цели нет
    np.testing.assert_allclose(p2, [-1, -1, -1, -1, 0])


def test_atr_dnya_vhoda_a_ne_tekushchego_dnya():
    atr = [2.0, 2, 10, 10, 10, 10]                      # день входа — ATR 2 (цель 101); дальше ATR растёт до 10 (цель 105)
    p = CH.chast(bary([100, 100, 101, 101, 101, 100], atr=atr), np.array([1.0, 1, 1, 1, 1, 0]), 0.5, 0.3)
    np.testing.assert_allclose(p, [1, 1, 1, 0.7, 0.7, 0])  # с ATR текущего дня (10) цели 105 не было бы
    atr2 = [10.0, 10, 2, 2, 2, 2]                       # ATR входа 10 (цель 105): текущий 2 дал бы срабатывание
    p2 = CH.chast(bary([100, 103, 103, 103, 103, 100], atr=atr2), np.array([1.0, 1, 1, 1, 1, 0]), 0.5, 0.3)
    np.testing.assert_allclose(p2, [1, 1, 1, 1, 1, 0])


def test_vtoroj_otrezok_nezavisim_ot_pervogo_i_vhod_ot_open_s():
    o = [100, 100, 100, 100, 50, 50, 50, 50]
    c = [100, 101, 100, 100, 50, 50.5, 51, 50]
    p = CH.chast(bary(c, o=o), np.array([1.0, 1, 1, 0, 1, 1, 1, 0]), 0.5, 0.3)
    np.testing.assert_allclose(p, [1, 1, 0.7, 0, 1, 1, 1, 0])   # 1-й: цель 101 на баре 1; 2-й: цель 51 на баре 6 = L → ничего


def test_atr_nan_celi_net_i_ishodnye_pozicii_ne_menyayutsya():
    z = np.array([1.0, 1, 1, 0])
    assert list(CH.chast(bary([100, 200, 200, 100], atr=np.nan), z, 0.5, 0.3)) == [1, 1, 1, 0]
    CH.chast(bary([100, 102, 102, 100]), z, 0.5, 0.3)
    assert list(z) == [1, 1, 1, 0]


def test_chislo_otrezkov_ne_menyaetsya_i_primenit_po_bumagam():
    r = {"bumagi": ["A", "B"], "bary": {"A": bary([100, 102, 102, 100]), "B": bary([100, 100, 100, 100])}}
    poz = {"A": np.array([1.0, 1, 1, 0]), "B": np.array([1.0, 1, 1, 0])}
    out = CH.primenit(r, poz, {"cel_atr": 0.5, "dolya": 0.5})
    np.testing.assert_allclose(out["A"], [1, 1, 0.5, 0])
    np.testing.assert_allclose(out["B"], [1, 1, 1, 0])
    for t in poz:
        assert len(P.otrezki(out[t])[0]) == len(P.otrezki(poz[t])[0])
