"""Р5-C6H5, G6: контроли — плацебо со сдвигом 252 без переноса (мутант 13), перестановка блоков по 22 (к2), контроль разрушает механизм (класс № 218 (е))."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c6 import h5_ctrl as K, h5_run as R, h5_syn as SY


@pytest.fixture(scope="module")
def panel():
    return SY.make_panel(n_tick=14, n_days=700, sigma=0.4, seed=5)


def _is_pure_shift(out, obj, tick, k):
    """out = obj, сдвинутый на ровно k строк бумаги вперёд: первые k — NaN, остальное — значения k строк назад, без переноса."""
    for t in tick.unique():
        ix = np.flatnonzero((tick == t).to_numpy())
        o, s = obj.to_numpy(float)[ix], out.to_numpy(float)[ix]
        if not (np.isnan(s[:k]).all() and np.array_equal(s[k:], o[:-k])):
            return False
    return True


def test_shift_is_exactly_252_without_wrap(panel):
    s = pd.Series(np.random.default_rng(0).normal(size=len(panel)), index=panel.index)
    assert _is_pure_shift(K.shift_by_ticker(s, panel["ticker"], panel["date"]), s, panel["ticker"], 252)


def test_mutant13_roll_or_251_caught(panel):
    s = pd.Series(np.random.default_rng(0).normal(size=len(panel)), index=panel.index)
    tk = panel["ticker"]

    def rolled(k):
        out = s.copy()
        for t in tk.unique():
            ix = np.flatnonzero((tk == t).to_numpy())
            out.iloc[ix] = np.roll(s.to_numpy()[ix], k)
        return out

    assert not _is_pure_shift(rolled(252), s, tk, 252)  # перенос: первые 252 не NaN
    assert not _is_pure_shift(K.shift_by_ticker(s, tk, panel["date"], 251), s, tk, 252)  # 251 вместо 252


def test_shift_refuses_unsorted_rows(panel):
    sh = panel.sample(frac=1.0, random_state=0)
    with pytest.raises(ValueError):
        K.shift_by_ticker(sh["rv"], sh["ticker"], sh["date"])


def test_perm_blocks_properties_and_determinism(panel):
    f = pd.DataFrame({"a": np.arange(len(panel), dtype=float), "b": np.arange(len(panel), dtype=float) * 2}, index=panel.index)
    out = K.perm_blocks_by_ticker(f, panel["ticker"], panel["date"], 3)
    again = K.perm_blocks_by_ticker(f, panel["ticker"], panel["date"], 3)
    other = K.perm_blocks_by_ticker(f, panel["ticker"], panel["date"], 4)
    assert out.equals(again) and not out.equals(other) and not out.equals(f)
    assert np.array_equal(out["b"].to_numpy(), 2 * out["a"].to_numpy())  # все столбцы переставлены одним порядком
    for t in panel["ticker"].unique():
        m = (panel["ticker"] == t).to_numpy()
        a, o = f["a"].to_numpy()[m], out["a"].to_numpy()[m]
        nb = len(a) // K.BLOCK
        assert sorted(o) == sorted(a)  # значения те же
        assert np.array_equal(o[nb * K.BLOCK:], a[nb * K.BLOCK:])  # неполный хвост остаётся
        blocks = o[: nb * K.BLOCK].reshape(nb, K.BLOCK)
        assert (np.diff(blocks, axis=1) == 1).all()  # блоки целы (внутри блока порядок прежний)


def _demeaned_corr(a, b, tick):
    ok = np.isfinite(a) & np.isfinite(b)
    df = pd.DataFrame({"a": a, "b": b, "t": tick})[ok]
    df[["a", "b"]] -= df.groupby("t")[["a", "b"]].transform("mean")
    return float(np.corrcoef(df["a"], df["b"])[0, 1])


def test_control_destroys_mechanism_ag_input_class_218e(panel):
    """Путь ln F_it несёт информацию о ln y (корреляция внутри бумаги высока); AGp (сдвиг 252) и к2 (блоки 22) — около нуля."""
    fr = SY.make_frame(panel, lambda f: np.full(len(f), -9.0))
    models = SY.models_for(panel)
    ly, tick = np.log(fr["y"].to_numpy()), fr["ticker"].to_numpy()
    real = _demeaned_corr(R.ag_lnit(fr, panel, models, None), ly, tick)
    sh = _demeaned_corr(R.ag_lnit(fr, panel, models, None, "shift"), ly, tick)
    pm = _demeaned_corr(R.ag_lnit(fr, panel, models, None, "perm", 9), ly, tick)
    assert real > 0.4, real
    assert abs(sh) < 0.15 and abs(pm) < 0.15, (sh, pm)


def test_control_destroys_mechanism_rb_features_class_218e(panel):
    """Признак 1 RB связан с будущей ln y (в мире, где она его содержит) у настоящих признаков и не связан у RBp и к2."""
    rng = np.random.default_rng(1)
    fr = SY.make_frame(panel, lambda f: np.full(len(f), -9.0))
    X = R.rb_matrix(fr, panel)
    sig = np.nan_to_num(X[:, 0] - np.nanmean(X[:, 0]))
    ly = 0.6 * sig + 0.05 * rng.normal(size=len(fr))
    tick = fr["ticker"].to_numpy()
    real = _demeaned_corr(X[:, 0], ly, tick)
    sh = _demeaned_corr(R.rb_matrix(fr, panel, "shift")[:, 0], ly, tick)
    pm = _demeaned_corr(R.rb_matrix(fr, panel, "perm", 2)[:, 0], ly, tick)
    assert real > 0.7 and abs(sh) < 0.15 and abs(pm) < 0.15, (real, sh, pm)


def test_control_unknown_name_refused(panel):
    fr = SY.make_frame(panel, lambda f: np.full(len(f), -9.0))
    with pytest.raises(ValueError):
        R.rb_matrix(fr, panel, "roll")
    with pytest.raises(ValueError):
        R.ag_lnit(fr, panel, SY.models_for(panel), None, "roll")
