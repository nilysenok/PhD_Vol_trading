"""Р7-K9, K9-2: F5cs под процедурой R — вложение θ = 0 ≡ F5c побитно (О7), эмбарго h = 5 (О6), PIT пула (О5/О6), границы δ, состояние σ. Синтетика с известным ответом."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.t4c7 import walk as W
from models_v2.gl3v.t4c9 import procr9 as PR, stupeni as ST
from tests.gl3v_t4c9_helpers import make_frame


@pytest.fixture(scope="module")
def fr():
    f = make_frame(5, nt=6, seed=21, hh_info=0.9)
    st, _ = ST.pit_state_sigma(f["tk"], f["d"], f["tp"], f["y"])
    return {**f, "state": st}


def test_design_is_indicator_times_difference():
    X = PR.design(np.array([1.0, 2.0, 3.0]), np.array([0, 1, 2]))
    assert X.tolist() == [[1, 0, 0], [0, 2, 0], [0, 0, 3]]


def test_zero_information_gives_f5c_bitwise_and_no_active_month(fr):
    """Известный ответ: HH½ ≡ P5½ ⇒ X ≡ 0 ⇒ θ = 0 в каждом месяце ⇒ F5cs ≡ F5c побитно."""
    same = {**fr, "hh": fr["b0"].copy()}
    out, snaps = PR.walk(same, same["hh"], same["state"])
    f5c = ST.f5c(same["b0"], same["hh"])
    assert np.array_equal(out.view(np.int64), f5c.view(np.int64))
    assert all(s["lam"] == 0.0 and (s["theta"] == 0).all() for s in snaps)         # active — пул допущен (≥ 252 дат), точка при этом не выбрана


def test_walk_activates_with_information_and_theta_inside_box(fr):
    out, snaps = PR.walk(fr, fr["hh"], fr["state"])
    act = [s for s in snaps if s["active"]]
    assert len(act) > 5 and any(s["lam"] > 0 for s in act)                    # при сильной информации точка допускается (θ ≠ 0 возможна)
    for s in snaps:
        assert (s["theta"] >= PR.BOX[0] - 1e-12).all() and (s["theta"] <= PR.BOX[1] + 1e-12).all()
        assert s["won"] in (0, 2, 3) or not s["active"]
    first = min(i for i, s in enumerate(snaps) if s["active"])
    assert all(not s["active"] for s in snaps[:first]) and snaps[first]["n_dates"] >= 252      # включение — после 252 закрытых дат


def test_embargo_is_h_5_in_blocks_and_mutant_embargo_1_is_visible(fr, monkeypatch):
    seen = []
    real = W.blocks_of

    def spy(d, tp, P, spec):
        seen.append(spec.embargo)
        return real(d, tp, P, spec)

    monkeypatch.setattr(W, "blocks_of", spy)
    PR.walk(fr, fr["hh"], fr["state"])
    assert seen and set(seen) == {5}                                         # эмбарго h = 5 при каждой переоценке, не умолчание 1
    # обучающие пары каждого блока заканчиваются не позже V_b − 5 сессий
    X = PR.design(fr["hh"] - fr["b0"], fr["state"])
    D = np.datetime64("2020-06-01")
    P = W.closed(fr["tp"], D)
    for T, V in W.blocks_of(fr["d"], fr["tp"], P, W.RSpec(embargo=5)):
        cal = np.unique(np.concatenate([fr["d"][P], fr["tp"][P]]))
        assert np.searchsorted(cal, fr["tp"][T].max()) <= np.searchsorted(cal, fr["tp"][V].min()) - 5
    _ = X


def test_pit_future_pairs_do_not_change_month(fr):
    """Меняем y пар с t⁺ ≥ D: переоценка месяца D и прежних месяцев не меняется (О5/О6: «закрыто + 1», пул t⁺ ≤ D)."""
    D = np.datetime64("2020-03-02")
    base, _ = PR.walk(fr, fr["hh"], fr["state"])
    f2 = {**fr, "y": np.where(fr["tp"] >= D, fr["y"] * 4.0, fr["y"])}
    alt, _ = PR.walk(f2, fr["hh"], fr["state"])
    until = fr["d"] < np.datetime64("2020-04-01")
    assert np.array_equal(base[until], alt[until])
    assert not np.array_equal(base[~until], alt[~until])                      # а следующие месяцы эти пары уже видят


def test_closed_plus_one_mutant_is_caught(fr):
    """Мутант «закрыто + 1»: пул t⁺ ≤ D вместо t⁺ < D — ряд месяца с парой t⁺ = D изменился бы от y этой пары."""
    D = np.datetime64("2020-03-02")
    mut = lambda tp, DD: np.flatnonzero(np.asarray(tp, "datetime64[ns]") <= np.datetime64(DD, "ns"))  # noqa: E731
    y2 = np.where(fr["tp"] == D, fr["y"] * 50.0, fr["y"])
    f2 = {**fr, "y": y2}
    assert (fr["tp"] == D).any()
    honest = lambda ff: PR.walk(ff, fr["hh"], fr["state"])[0]  # noqa: E731
    assert np.array_equal(honest(fr)[fr["d"] < np.datetime64("2020-04-01")], honest(f2)[fr["d"] < np.datetime64("2020-04-01")])
    ref = PR.walk(fr, fr["hh"], fr["state"], closed=mut)[0]
    alt = PR.walk(f2, fr["hh"], fr["state"], closed=mut)[0]
    assert not np.array_equal(ref[fr["d"] < np.datetime64("2020-04-01")], alt[fr["d"] < np.datetime64("2020-04-01")])


def test_placebo_shifts_state_not_hh(fr):
    f = PR.f5csp(fr)[0]
    st = ST.shifted(fr["state"], fr["tk"], fr["d"], fill=1.0).astype(int)
    g = PR.walk(fr, fr["hh"], st)[0]
    assert np.array_equal(f, g)                                               # F5csp = тот же проход на сдвинутом состоянии; HH½ не сдвинут (мутант № 9)
    assert not np.array_equal(f, PR.f5cs(fr)[0])


def test_grid_box_and_lams_declared():
    assert PR.BOX == (-0.2, 0.3) and PR.LAMS == (0.1, 0.01, 0.001) and PR.EMBARGO_H == 5 and PR.N_STATES == 3
    assert PR.level_dev([0.0, -0.2, 0.3]) == 0.0 and PR.level_dev([0.31, 0, 0]) == pytest.approx(0.01)
