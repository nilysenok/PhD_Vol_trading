"""Р5-C5H1, G5: PIT ступеней и мутанты карточки № 6, 7, 14. Подмены — monkeypatch (восстанавливается; класс № 43)."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c5 import h1_core as C, h1_steps as S
from models_v2.gl3v.t4c5.h1syn import make_panel, to_h5

CUT = pd.Timestamp("2019-09-18")  # середина месяца, после прогрева γ


@pytest.fixture(scope="module")
def panels():
    fr1 = make_panel(n_days=520, n_tick=13, seed=5)
    return fr1, to_h5(fr1)


def corrected(name, fr1, fr5):
    h5 = name.startswith("M1w")
    fr = fr5 if h5 else fr1
    out, _ = S.run_step(name, fr, fr1 if h5 else None)
    return fr["date"].to_numpy(), out - fr["lf"].to_numpy()


def future_broken(frame, cut=CUT):
    """Строки с t⁺ > cut: цель и база изменены."""
    m = frame["tp"] > cut
    return frame.assign(y=np.where(m, frame["y"] * 3.0, frame["y"]), lf=np.where(m, frame["lf"] + 0.5, frame["lf"]))


def pit_diff(name, panels):
    """Макс. |разность поправки| на строках date ≤ cut при порче будущего (t⁺ > cut)."""
    fr1, fr5 = panels
    d0, c0 = corrected(name, fr1, fr5)
    d1, c1 = corrected(name, future_broken(fr1), future_broken(fr5))
    k = d0 <= np.datetime64(CUT)
    return float(np.nanmax(np.abs(c0[k] - c1[k]))), int(k.sum())


@pytest.mark.parametrize("name", sorted(S.SPEC))
def test_honest_steps_are_pit(panels, name):
    diff, n = pit_diff(name, panels)
    assert n > 500 and diff == 0.0


def test_baseline_correction_is_nonzero_at_cut(panels):
    fr1, fr5 = panels
    d, c = corrected("M1", fr1, fr5)
    assert np.abs(c[d <= np.datetime64(CUT)]).max() > 1e-4  # тест не вакуумный


def mutant_errors_by_date(fr):
    """№ 6: ẽ по паре «закрыто + 1» — ошибка записывается на дату d строки, а не на t⁺."""
    C.check_frame(fr)
    e = np.log(fr["y"].to_numpy(float)) - fr["lf"].to_numpy(float)
    return fr.assign(e=e).pivot(index="date", columns="ticker", values="e")


def test_mutant6_errors_closed_plus_one_is_caught(panels, monkeypatch):
    monkeypatch.setattr(C, "errors", mutant_errors_by_date)
    for name in ("M1", "M1o"):
        assert pit_diff(name, panels)[0] > 1e-6


def test_mutant7_zbar_whole_sample_is_caught(panels, monkeypatch):
    monkeypatch.setattr(C, "expanding_prior", lambda s: s * 0.0 + s.mean())
    for name in ("M1", "M1w"):
        assert pit_diff(name, panels)[0] > 1e-6


@pytest.mark.parametrize("pool", ["whole", "plus_one_month"])
def test_mutant7_gamma_pool_not_closed_is_caught(panels, monkeypatch, pool):
    def mut(tp, start):
        return np.ones(len(tp), bool) if pool == "whole" else tp < start + np.timedelta64(28, "D")
    monkeypatch.setattr(C, "pool_mask", mut)
    assert pit_diff("M1", panels)[0] > 1e-6


def test_mutant14_window_shifted_plus_one_is_caught(panels, monkeypatch):
    monkeypatch.setattr(C, "window_mean", lambda s, w: s.rolling(w, min_periods=w).mean().shift(-1))
    for name in ("M1w", "M1wo"):
        assert pit_diff(name, panels)[0] > 1e-6


def test_monkeypatch_restored_after_mutants(panels):
    assert pit_diff("M1", panels)[0] == 0.0 and pit_diff("M1w", panels)[0] == 0.0
