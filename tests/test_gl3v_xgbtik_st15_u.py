"""xgbtik, Т19у (усадка поправки деревьев к опоре; круг 7, лист Л1): известный ответ на синтетике, причинность, воспроизведение на одной реальной ячейке.

Известный ответ: ŷ = опора + w·(деревья − опора); w = 1 — деревья, w = 0 — опора, w и 1 − w не перепутаны; s²-обуч. — по final_train, s²-вал. и остатки — по валидации;
строка прогноза зависит только от своих опоры и деревьев (изменение ŷ деревьев в поздней строке не меняет раннюю). Реальная ячейка (если данные есть): w = 1 побитно = T12_18gp12,
w = 0 побитно = T18gp_0 (то же, что гейты G1, G2 на всех ячейках — `st15_sverka`).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_gl3v_xgbtik_st15_helpers import reg  # noqa: F401  (фикстура)

from models_v2.gl3v.xgbtik import st15_cell as C, st15_stages as S, store
from models_v2.gl3v.xgbtik.consts import CELLS, MATRIX


def synth():
    """Три маски: fin (2 строки), va (2 строки), te (3 строки); опора 0, деревья fin 0 и 4, валидация 0 и 8; y = 0 и 1 на fin и va."""
    n = 7
    df = pd.DataFrame({"ticker": "AAA", "date": pd.date_range("2020-01-01", periods=n), "tp5": pd.date_range("2020-01-06", periods=n)})
    fin, va, te = (np.zeros(n, dtype=bool) for _ in range(3))
    fin[:2], va[2:4], te[4:] = True, True, True
    y = np.array([0.0, 1.0, 0.0, 1.0, 0.5, 0.5, 0.5])
    c = SimpleNamespace(df=df, rv=np.exp(y), y=y, fin=fin, va=va, te=te)
    P = SimpleNamespace(c=c, h=5, b_fin=np.zeros(2), t_fin=np.array([0.0, 4.0]), b_va=np.zeros(2), t_va=np.array([0.0, 8.0]), b_te=np.array([1.0, 1.0, 1.0]),
                        t_te=np.array([5.0, 9.0, 13.0]))
    return P


def test_shrink_znachenie_i_poryadok_vesa():
    b, t = np.array([1.0, 2.0]), np.array([3.0, 6.0])
    assert np.allclose(C.shrink(b, t, 0.5), [2.0, 4.0])
    assert np.allclose(C.shrink(b, t, 0.25), [1.5, 3.0])  # 0,25 от поправки, а не 0,75
    assert np.allclose(C.shrink(b, t, 0.75), [2.5, 5.0])
    assert np.array_equal(C.shrink(b, t, 1.0), t) and np.array_equal(C.shrink(b, t, 0.0), b)


def test_assemble_izvestnyj_otvet():
    P = synth()
    # y = [0, 1], деревья [0, 4], опора 0: w = 0,25 → ŷ = [0, 1], остатки [0, 0], s² = 0; w = 0,75 → ŷ = [0, 3], остатки [0, −2], s² = 2; w = 1 → [0, −3], s² = 4,5
    # валидация: деревья [0, 8] — w = 0,25 → остатки [0, −1], s² = 0,5; w = 0,75 → [0, −5], 12,5; w = 1 → [0, −7], 24,5; w = 0 → [0, 1], 0,5 (s²-вал. ≠ s²-обуч.)
    for w, s2, s2v in ((0.25, 0.0, 0.5), (0.75, 2.0, 12.5), (1.0, 4.5, 24.5), (0.0, 0.5, 0.5)):
        rows, res = C.assemble(P, w)
        assert rows["s2_tr"].iloc[0] == pytest.approx(s2) and rows["s2_val"].iloc[0] == pytest.approx(s2v), w
        assert np.allclose(rows["yhat"], 1.0 + w * (np.array([5.0, 9.0, 13.0]) - 1.0)), w
        assert np.allclose(res["yhat"], w * np.array([0.0, 8.0]))
        assert list(rows.columns) == ["ticker", "date", "tdate", "rv", "y", "yhat", "s2_tr", "s2_val"]


def test_stroka_ne_vidit_budushchego():
    P = synth()
    r0, _ = C.assemble(P, 0.5)
    P.t_te = np.array([5.0, 9.0, 99.0])  # изменена только последняя (поздняя) строка прогноза
    r1, _ = C.assemble(P, 0.5)
    assert np.array_equal(r0["yhat"].to_numpy()[:2], r1["yhat"].to_numpy()[:2]) and r0["yhat"].iloc[2] != r1["yhat"].iloc[2]


def test_pustaya_i_nulevaya_dispersiya_ne_tihaya():
    P = synth()
    P.c.rv = np.zeros(7)  # RV = 0 у всех строк: ln не определён, s² — nan, а не 0 и не число
    rows, _ = C.assemble(P, 0.5)
    assert np.isnan(rows["s2_tr"].iloc[0]) and np.isnan(rows["s2_val"].iloc[0])


@pytest.mark.skipif(not (MATRIX.exists() and store.paths(S.SOURCE, "SBER", 5, 2019)[0].exists() and store.paths(S.ZERO, "SBER", 5, 2019)[0].exists()), reason="нет данных")
def test_real_w1_i_w0_vosproizvodyat(reg):
    from models_v2.gl3v.common import data
    panel = pd.read_parquet(MATRIX)
    P = C.tree_parts(panel, "SBER", 5, 2019, data.feature_cols())
    for w, ref in ((1.0, S.SOURCE), (0.0, S.ZERO)):
        rows, _ = C.assemble(P, w)
        old = pd.read_parquet(store.paths(ref, "SBER", 5, 2019, CELLS)[0])
        for col in ("yhat", "s2_tr", "s2_val"):
            assert np.abs(rows[col].to_numpy() - old[col].to_numpy()).max() <= 1e-10, (w, col)
