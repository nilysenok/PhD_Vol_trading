"""L3: движки S5 (pivot) и S6 (VWAP) на синтетике с известным ответом.

Ловят подложенные ошибки: уровни pivot по текущей неделе, исполнение не по close.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# пути относительно файла: мутационная копия scripts/diap + tests/diap тестирует свой код
# (conftest.py занят замком хука testy.md п. 7, поэтому путь прописан здесь)
_S = Path(__file__).resolve().parents[2] / "scripts" / "diap"
sys.path[:0] = [str(_S), str(_S / "legacy_c22a4b3")]

import s5_rerun  # noqa: E402
import s5s6_rerun  # noqa: E402

N = 260
WARMUP = 200


def _ind(n=N):
    return {"adx14": np.full(n, 10.0), "sma20_slope10": np.zeros(n), "vol_regime": np.full(n, 0.5),
            "bb_width": np.full(n, 0.01), "bw_p30": np.full(n, 0.02), "vf_pass": np.ones(n, bool)}


def test_l3_pivot_nedelnyj_po_proshloj_nedele():
    # три ISO-недели (пн–пт): 05–09.01.2026, 12–16.01, 19–23.01
    dates = pd.bdate_range("2026-01-05", periods=15)
    h, l_, c = np.full(15, 105.0), np.full(15, 95.0), np.full(15, 100.0)
    h[2], l_[3], c[4] = 110.0, 90.0, 100.0           # неделя 1: H=110, L=90, C(последний)=100
    h[5:10], l_[5:10], c[5:10] = 200.0, 150.0, 180.0  # неделя 2: H=200, L=150, C=180
    h[10:], l_[10:], c[10:] = 300.0, 250.0, 280.0
    df = pd.DataFrame({"ticker": "X", "date": dates, "high": h, "low": l_, "close": c})
    P, S1, S2, R1, R2, _ = s5_rerun.calc_pivot_weekly(df, "X", "classic")
    assert np.isnan(P[:5]).all()                       # у первой недели нет прошлой
    np.testing.assert_allclose(P[5:10], 100.0)         # (110+90+100)/3
    np.testing.assert_allclose(S1[5:10], 90.0)         # 2P-H
    np.testing.assert_allclose(R1[5:10], 110.0)        # 2P-L
    np.testing.assert_allclose(P[10:], (200 + 150 + 180) / 3)


def test_l3_pivot_mesyachnyj_fibonacci_po_proshlomu_mesyacu():
    dates = pd.to_datetime(["2026-01-05", "2026-01-20", "2026-01-30", "2026-02-02", "2026-02-27",
                            "2026-03-02"])
    h = np.array([110.0, 105.0, 105.0, 300.0, 300.0, 400.0])
    l_ = np.array([100.0, 90.0, 95.0, 200.0, 250.0, 300.0])
    c = np.array([105.0, 100.0, 100.0, 250.0, 280.0, 350.0])
    df = pd.DataFrame({"ticker": "X", "date": dates, "high": h, "low": l_, "close": c})
    P, S1, S2, R1, R2, _ = s5_rerun.calc_pivot_monthly(df, "X", "fibonacci")
    assert np.isnan(P[:3]).all()
    p, rng = (110.0 + 90.0 + 100.0) / 3, 20.0           # январь: H=110, L=90, C(последний)=100
    np.testing.assert_allclose(P[3:5], p)
    np.testing.assert_allclose(S1[3:5], p - 0.382 * rng)
    np.testing.assert_allclose(R1[3:5], p + 0.382 * rng)
    np.testing.assert_allclose(P[5], (300.0 + 200.0 + 280.0) / 3)  # февраль -> март


def test_l3_s5_signaly_i_vyhod_cherez_pivot():
    P, S1, R1 = np.full(N, 100.0), np.full(N, 90.0), np.full(N, 110.0)
    close = np.full(N, 100.0)
    close[250], close[251], close[252] = 85.0, 101.0, 120.0
    sig, ex = s5_rerun.gen_s5_signals_v2(close, _ind(), P, S1, R1, 2)
    assert list(np.nonzero(sig)[0]) == [250, 252]
    assert sig[250] == 1 and sig[252] == -1
    assert list(np.nonzero(ex)[0]) == [251, 253]       # пересечение P снизу вверх и сверху вниз
    # фильтр: ADX выше порога запрещает вход
    ind = _ind()
    ind["adx14"][250] = 40.0
    sig2, _ = s5_rerun.gen_s5_signals_v2(close, ind, P, S1, R1, 2)
    assert sig2[250] == 0


def test_l3_s5_pustaya_lenta_bez_signalov():
    nan = np.full(N, np.nan)
    sig, ex = s5_rerun.gen_s5_signals_v2(np.full(N, 100.0), _ind(), nan, nan, nan, 2)
    assert not sig.any() and not ex.any()


def test_l3_vwap_vychislenie():
    c = np.arange(1.0, 31.0)
    cache = s5s6_rerun.precompute_vwap_cache_ext(c, c, c, np.ones(30), [5])
    vwap, dev = cache[5]
    assert np.isnan(vwap[:4]).all()
    np.testing.assert_allclose(vwap[4:], c[4:] - 2.0)  # среднее последних 5 цен
    assert (dev[4:] == 1e-12).all()                    # c-vwap константа -> std 0 -> нижняя граница


def test_l3_s6_signaly_i_dir_bias():
    close = np.full(N, 100.0)
    close[250], close[252] = 97.0, 103.0               # ниже VWAP-2*1 и выше VWAP+2*1
    vwap, dev = np.full(N, 100.0), np.ones(N)
    sig, ex = s5s6_rerun.gen_s6_signals_v2(close, _ind(), vwap, dev, 2.0, 1)
    assert sig[250] == 1 and sig[252] == -1 and np.count_nonzero(sig) == 2
    assert ex[251] and not ex[250]                     # |close-vwap| < 0.5*dev
    bear = np.zeros(N)                                 # медвежий тренд: только шорты
    sig_b, _ = s5s6_rerun.gen_s6_signals_v2(close, _ind(), vwap, dev, 2.0, 1, bear)
    assert sig_b[250] == 0 and sig_b[252] == -1


@pytest.mark.parametrize("bt", [s5_rerun.bt_range_pivot_v3, s5s6_rerun.bt_range_vwap_v3])
def test_l3_ispolnenie_po_close_signalnogo_bara(bt):
    close = np.full(N, 100.0)
    close[250], close[251], close[253] = 90.0, 91.0, 93.0
    high, low = close + 1.0, close - 1.0
    low[253] = 50.0                                    # стоп пробит внутри бара 253
    sig = np.zeros(N, np.int8)
    sig[250] = 1
    big = np.full(N, 50.0)                             # тейк = 140, не достигается
    sl = np.full(N, 8.0)                               # стоп = 82
    pos, trades = bt(sig, np.zeros(N, bool), close, high, low, np.full(N, 10.0), sl, big,
                     30.0, 10, -1.0, 0, WARMUP, N, 1)
    assert pos[249] == 0.0 and pos[250] == 1.0         # вход на баре сигнала, не позже
    assert len(trades) == 1
    t = trades[0]
    assert t[0] == 250 and t[1] == 253
    assert t[3] == close[250]                          # вход по close сигнального бара
    assert t[4] == close[253]                          # выход по close бара срабатывания, не по уровню стопа
    assert pos[253] == 0.0
