"""E3T [PIT]: порча баров после d 18:40 не меняет узлы; строка выпуска без rv и rv не входит в прогноз (№ 142, 164, 167–172)."""
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from dre2_helpers import SLOW, guard  # noqa: F401
from dre2_nodes_helpers import F8, K23, ND, SRC, IO, clean, corrupt_nodes, diff_fields, eq, nodes, patched, refused, memo_k23, pit
from models_v2.s17 import fwd_x1 as FX

CUT = "2026-11-06"


def chk_pit(mod):
    """Порча всех баров 18 инструментов с begin > d 18:40 (включая 18:50 дня d и дни после) не меняет ни одно поле Nodes (K1, K2/K3, cfg8, X1, склад, X_w5, states, z)."""
    from dre2_nodes_helpers import corrupt_src
    got = nodes(CUT, src=corrupt_src(CUT), mod=mod)
    bad = diff_fields(got, clean(CUT))
    assert not bad, "поля изменились от порчи после 18:40: %s" % bad


def test_corruption_after_d_1840_changes_nothing_bitwise():
    chk_pit(ND)


@SLOW
def test_sensitivity_corruption_from_1830_changes_the_nodes():
    """Тест не вакуумный: порча легального бара 18:40 (с 18:30) меняет узлы."""
    try:
        bad = diff_fields(corrupt_nodes(CUT, 10), clean(CUT))
    except ValueError as e:      # порча легального бара ломает сверку rv сохранённых строк — громкий отказ (не молчаливая подмена)
        assert "X1" in str(e) or "tab" in str(e) or "rv" in str(e), str(e)
        return
    assert "daily" in bad and "k1" in bad, bad


def test_rows_of_nodes_do_not_extend_past_cut_and_t_plus_is_expected():
    n = clean(CUT)
    c = pd.Timestamp(CUT)
    for name, key in (("k1", "d"), ("k23", "date"), ("cfg8", "d"), ("x1", "d")):
        df = getattr(n, name)
        assert df[key].max() == c and df["t_plus" if name != "k1" else "target_date"].iloc[-1] == n.t_plus_exp, name
    assert n.tab.index.max() == c


def test_issue_row_rv_is_nan_in_all_frames():
    n = clean("2026-11-10")
    assert all(np.isnan(v) for v in (n.k1["rv"].iloc[-1], n.k23["rv"].iloc[-1], n.cfg8["rv"].iloc[-1], n.x1["rv"].iloc[-1], n.tab["rv_next"].iloc[-1]))
    assert n.k23["rv"].iloc[:-1].notna().all() and n.cfg8["rv"].iloc[:-1].notna().all()


def test_rv_of_issue_row_does_not_enter_cfg8_and_x1_forecast_of_issue_row():
    """rv_next строки выпуска в tab = 7,0 не меняет строку выпуска cfg8; rv = 7,0 в cfg8 не меняет строку выпуска X1 (все столбцы, кроме rv)."""
    n = clean("2026-11-10")
    tab2 = n.tab.copy()
    tab2.iloc[-1, tab2.columns.get_loc("rv_next")] = 7.0
    b2 = F8.build_cfg8(pd.Timestamp("2026-11-10"), SRC, inp=dict(tab=tab2, zmap=n.zmap))
    cols = [c for c in n.cfg8.columns if c not in ("rv",)]
    assert eq(n.cfg8[cols].tail(1).reset_index(drop=True), b2[cols].tail(1).reset_index(drop=True))
    c2 = n.cfg8.copy()
    c2.loc[c2.index[-1], "rv"] = 7.0
    x2 = FX.run_x1(c2, n.tab, n.states)[0]
    cx = [c for c in n.x1.columns if c != "rv"]
    assert eq(n.x1[cx].tail(1).reset_index(drop=True), x2[cx].tail(1).reset_index(drop=True))


def test_junk_rv_in_issue_row_of_k23_or_cfg8_is_refused():
    """Строка выпуска с rv ≠ NaN (k23 или cfg8) — отказ, а не молчаливое использование."""
    real_k, real_c = K23.build_k23, F8.build_cfg8
    with memo_k23():
        k = K23.build_k23
        with mock.patch.object(K23, "build_k23", lambda *a, **kw: k(*a, **kw).assign(rv=7.0)):
            refused(ND.nodes_at, "2026-11-10", SRC, pit(), nodes_dir="/nonexistent_dre_nd", arch_end_d="2026-11-09")
        with mock.patch.object(F8, "build_cfg8", lambda *a, **kw: real_c(*a, **kw).assign(rv=7.0)):
            refused(ND.nodes_at, "2026-11-10", SRC, pit(), nodes_dir="/nonexistent_dre_nd", arch_end_d="2026-11-09")
    assert K23.build_k23 is real_k and F8.build_cfg8 is real_c


def test_stub_rv_of_pairs_beyond_d_do_not_change_issue_row_through_k1_pairs():
    """rv пар с t⁺ > d: `rv_of_pairs` берёт rv у пары K1 по ключу d; пара выпуска (rv NaN) даёт NaN, а не значение из будущего."""
    n = clean("2026-11-10")
    rows = pd.DataFrame({"d": [pd.Timestamp("2026-11-10")], "t_plus": [pd.NaT], "x": [1.0]})
    got = ND.rv_of_pairs(rows, n.k1, "d")
    assert np.isnan(got["rv"].iloc[0]) and got["t_plus"].iloc[0] == pd.Timestamp("2026-11-11")
