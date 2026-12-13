"""Р5-C5H1, G6–G7: контроли M1p, M1o, перестановка z (к2) разрушают именно проверяемый механизм; мутант № 8 (`np.roll`)."""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c5 import h1_core as C, h1_steps as S
from models_v2.gl3v.t4c5.h1syn import make_panel, qlike

PKG = Path(C.__file__).parent


@pytest.fixture(scope="module")
def panel():
    return make_panel(n_days=900, n_tick=14, seed=11)


def gain(fr, name, **kw):
    """Выигрыш QLIKE против базы на синтетике (только тест; реальных данных нет), после прогрева."""
    late = (fr["date"] > fr["date"].unique()[400]).to_numpy()
    out, _ = S.run_step(name, fr, **kw)
    y = fr["y"].to_numpy()[late]
    return qlike(y, fr["lf"].to_numpy()[late]) - qlike(y, out[late])


def test_m1_gains_on_synthetic_signal_and_panel_beats_own(panel):
    g1, go = gain(panel, "M1"), gain(panel, "M1o")
    assert g1 > 0.02 and go > 0.0 and g1 > go * 1.1   # панель — менее шумная оценка общего шока


def test_m1p_destroys_timing_keeps_magnitude(panel):
    assert abs(gain(panel, "M1p")) < 0.02 * gain(panel, "M1")
    E = C.errors(panel)
    x, xp = C.x_common(E, 1), C.x_common(E, 1, shift=C.SHIFT)
    nxt = C.z_series(E).shift(-1)
    assert x.corr(nxt) > 0.5 and abs(xp.corr(nxt)) < 0.15
    assert np.array_equal(xp.to_numpy()[C.SHIFT:], x.to_numpy()[:-C.SHIFT], equal_nan=True)  # значения те же


def test_m1p_exact_shift_252_no_wrap():
    E = C.errors(make_panel(n_days=700, n_tick=13, seed=2))
    x, xp = C.x_common(E, 1), C.x_common(E, 1, shift=252)
    assert xp.iloc[:252].isna().all() and xp.iloc[252:].notna().sum() > 400
    assert xp.iloc[252] == x.iloc[0] or (np.isnan(xp.iloc[252]) and np.isnan(x.iloc[0]))
    assert xp.iloc[300] == x.iloc[48] or (np.isnan(xp.iloc[300]) and np.isnan(x.iloc[48]))


def test_m1wp_same_shift_on_window(panel):
    E = C.errors(panel)
    x, xp = C.x_common(E, 5), C.x_common(E, 5, shift=252)
    assert xp.iloc[:252].isna().all() and np.array_equal(xp.to_numpy()[252:], x.to_numpy()[:-252], equal_nan=True)


@pytest.mark.parametrize("seed", range(1, 20))
def test_perm_z_control_destroys_signal_all_19_seeds(panel, seed):
    assert gain(panel, "M1", seed=seed) < 0.15 * gain(panel, "M1")


def test_perm_blocks_structure_and_determinism():
    s = pd.Series(np.arange(100.0), index=pd.bdate_range("2020-01-01", periods=100))
    p = C.perm_blocks(s, 3, 22)
    blocks = [tuple(p.to_numpy()[i:i + 22]) for i in range(0, 88, 22)]
    assert all(b in {tuple(s.to_numpy()[i:i + 22]) for i in range(0, 88, 22)} for b in blocks) and len(set(blocks)) == 4
    assert np.array_equal(p.to_numpy()[88:], s.to_numpy()[88:])             # хвост остаётся
    assert np.array_equal(p.to_numpy(), C.perm_blocks(s, 3, 22).to_numpy())  # seed определяет
    assert not np.array_equal(p.to_numpy(), C.perm_blocks(s, 4, 22).to_numpy())
    assert sorted(p) == sorted(s)


def test_no_np_roll_in_h1_modules():
    for f in PKG.glob("h1*.py"):
        for n in ast.walk(ast.parse(f.read_text())):
            assert not (isinstance(n, ast.Attribute) and n.attr == "roll"), f.name


def test_mutant8_roll_shift_is_caught(monkeypatch):
    fr = make_panel(n_days=700, n_tick=13, seed=2)
    E = C.errors(fr)
    monkeypatch.setattr(C, "shift_series", lambda s, k: pd.Series(np.roll(s.to_numpy(), k), index=s.index))
    xp = C.x_common(E, 1, shift=252)
    assert xp.iloc[:252].notna().any()                       # перенос с конца: честная проверка «первые 252 — NaN» падает
    cut = pd.Timestamp("2019-09-18")
    broke = fr.assign(y=np.where(fr["tp"] > cut, fr["y"] * 3.0, fr["y"]))
    a = C.x_common(C.errors(fr), 1, shift=252)
    b = C.x_common(C.errors(broke), 1, shift=252)
    k = a.index <= cut
    assert not np.array_equal(a.to_numpy()[k], b.to_numpy()[k], equal_nan=True)  # будущее попало в прошлое
