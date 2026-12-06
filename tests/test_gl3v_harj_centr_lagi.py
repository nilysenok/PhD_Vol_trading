"""HARJ-CENTR, T5: лаги скачка 1, 2, 3, 5, 10, 22. (а) Лаги 1, 5, 22 побитно равны готовым столбцам `jump_lag1/5/22` реальной панели; (б) лаги 2, 3, 10 — `jump`, сдвинутый на k строк СВОЕЙ бумаги: признак на дату t не зависит
от данных после t и первые k строк каждой бумаги пусты (нет сдвига через границу бумаг); (в) окно дефектного дня покрывает наибольший лаг клетки (лаг 22 — 23 строки, остальные — 22). Мутанты: сдвиг вперёд, сдвиг через бумаги,
лаг k − 1, окно дефектного дня всегда 22."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_centr import ct_dvizhok as CD, ct_spec as S
from models_v2.gl3v.harj_k3 import k3_dvizhok as D
from tests.test_gl3v_harj_centr_kit import cell, killed_assert, load_mutant, synth

CD_MOD, SP_MOD = "models_v2.gl3v.harj_centr.ct_dvizhok", "models_v2.gl3v.harj_centr.ct_spec"


def eq(a, b) -> bool:
    return bool(np.array_equal(a, b, equal_nan=True))


def check_ready(CDm, p: pd.DataFrame) -> None:
    for k in (1, 5, 22):
        assert eq(CDm.lag_col(p, k), p[f"jump_lag{k}"].to_numpy()), f"лаг {k} ≠ готовому столбцу jump_lag{k}"


def check_pit(CDm, p: pd.DataFrame, lags=(2, 3, 10)) -> None:
    """Признак на дату t не зависит от данных после t; первые k строк бумаги — NaN."""
    ix = p.groupby("ticker", sort=False).indices
    t0 = next(iter(ix))
    r0 = ix[t0][300]
    q = p.copy()
    q.loc[ix[t0][301:], "jump"] = q.loc[ix[t0][301:], "jump"] * 7.0 + 1e-3  # будущее этой бумаги изменено
    for k in lags:
        a, b = CDm.lag_col(p, k), CDm.lag_col(q, k)
        rows = np.concatenate([ix[t0][:301], np.concatenate([v for t, v in ix.items() if t != t0])])
        assert eq(a[rows], b[rows]), f"лаг {k}: признак зависит от данных после t"
        assert eq(a[ix[t0][k:]], p["jump"].to_numpy()[ix[t0][:-k]]), f"лаг {k}: не сдвиг jump на {k} строк"
        for v in ix.values():
            assert np.isnan(a[v[:k]]).all(), f"лаг {k}: первые {k} строк бумаги не пусты (сдвиг через границу бумаг)"
    assert r0 == ix[t0][300]


def test_ready_columns_lag_1_5_22_bitwise_on_real_panel():
    check_ready(CD, D.load_panel("full"))


def test_new_lags_use_only_past_and_own_ticker():
    check_pit(CD, synth(0.5, (1,), end="2016-12-30", tickers=("AFLT", "ALRS", "HYDR")))


def test_features_row_equals_hand_value():
    p = synth(0.5, (1,), end="2015-06-30", tickers=("AFLT", "ALRS"))
    c = cell(0.5, (2, 3, 10))
    J = CD.jump_matrix(p, c)
    q = p[p["ticker"] == "ALRS"].reset_index(drop=True)
    i0 = int(np.flatnonzero((p["ticker"] == "ALRS").to_numpy())[0])
    for col, k in zip(J.T, (0, 2, 3, 10)):
        assert col[i0 + 40] == q["jump"].iloc[40 - k]  # ручное значение: jump на k строк раньше той же бумаги


def test_jump_matrix_order_jt_then_lags_ascending():
    p = synth(0.5, (1,), end="2015-06-30", tickers=("AFLT",))
    assert cell(0.5, (1, 5)).jcols == ("jump", "jump_lag1", "jump_lag5") and cell(0.5, ()).jcols == ("jump",)
    assert CD.jump_matrix(p, cell(0.5, (1, 22))).shape[1] == 3


def check_win_rows(CDm, Cell, p: pd.DataFrame) -> None:
    """Дефектный день j бумаги: помечены строки j … j + win_rows − 1 (признак лага k на строке j + k использует загрязнённый `jump` j) и строка цели j − h."""
    t = "AFLT"
    ix = np.flatnonzero((p["ticker"] == t).to_numpy())
    j, h = 200, 5
    days = pd.DataFrame({"ticker": [t], "date": [p["date"].to_numpy()[ix[j]]]})
    for lagi in ((10,), (22,), (1, 5), ()):
        c = Cell(lagi)
        flag = D.defect_flags(p, days, c, h)
        want = np.zeros(len(ix), bool)
        want[j:j + max(22, max(lagi, default=0) + 1)] = True
        want[j - h] = True
        assert eq(flag[ix], want), f"лаги {lagi}: окно дефектного дня {int(flag[ix].sum())} строк, нужно {int(want.sum())}"
        assert all(j + k < j + c.win_rows and flag[ix[j + k]] for k in lagi)


def test_defect_window_covers_largest_lag():
    p = synth(0.5, (1,), end="2015-12-31", tickers=("AFLT", "ALRS"))
    check_win_rows(CD, lambda lagi: cell(0.5, lagi), p)
    assert cell(0.5, (22,)).win_rows == 23 and cell(0.5, (10,)).win_rows == 22 and cell(0.5, ()).win_rows == 22 and all(cell(0.5, (k,)).win_rows > k for k in S.LAGS)


def test_mutant_lead_shift_is_caught():
    m = load_mutant(CD_MOD, "shift(k)", "shift(-k)", "lead")
    assert killed_assert(check_pit, m, synth(0.5, (1,), end="2016-12-30", tickers=("AFLT", "ALRS", "HYDR")))
    assert killed_assert(check_ready, m, D.load_panel("full"))


def test_mutant_lag_over_tickers_is_caught():
    m = load_mutant(CD_MOD, 'p.groupby("ticker", sort=False)["jump"].shift(k).to_numpy(dtype=float)', 'p["jump"].shift(k).to_numpy(dtype=float)', "xtk")
    assert killed_assert(check_pit, m, synth(0.5, (1,), end="2016-12-30", tickers=("AFLT", "ALRS", "HYDR")))


def test_mutant_lag_k_minus_1_is_caught():
    m = load_mutant(CD_MOD, "shift(k)", "shift(k + 1)", "k1")
    assert killed_assert(check_ready, m, D.load_panel("full"))


def test_mutant_defect_window_always_22_is_caught():
    m = load_mutant(SP_MOD, "return max(22, max(self.lagi, default=0) + 1)", "return 22", "w22")
    p = synth(0.5, (1,), end="2015-12-31", tickers=("AFLT", "ALRS"))
    assert killed_assert(check_win_rows, CD, lambda lagi: m.Kl("K99.T", 0.5, lagi, 66, 1.0), p)


@pytest.mark.parametrize("bad", [(1, 1), (2, 1), (23,), (0,), (-1,)])
def test_lag_set_validated(bad):
    with pytest.raises(SystemExit):
        S.check_cell(S.Kl("K99.T", 0.5, bad, 66, 1.0))
