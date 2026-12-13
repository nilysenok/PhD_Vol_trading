"""W12-ME, медленные проверки (`WME_SLOW=1`): боевой путь `fit_month` с естественным правилом выбора λ (без подмены `decide`) на нескольких активных месяцах и трёх рядах —
порча RV/J сессий > D и целей пар t⁺ > D не меняет θ месяца, λ*, G и прогноз дней ≤ d_k побитно; полный проход мира памяти — инварианты ряда. Синтетика, seeds 74950…74952."""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("WME_SLOW") != "1", reason="медленные тесты: WME_SLOW=1")

_s = importlib.util.spec_from_file_location("wme_h_slow", Path(__file__).with_name("test_s18_wme_h.py"))
H = importlib.util.module_from_spec(_s)
_s.loader.exec_module(H)
from models_v2.s18 import wme_data as MD  # noqa: E402
from models_v2.s18 import wme_syn as SY  # noqa: E402
from models_v2.s18 import wme_walk as W  # noqa: E402

WORLD = H.make_world(74950)
I = WORLD.I
Y = SY.mem(I, 74951)
MS = W.months(I)
ACTIVE = [(a, b) for a, b in MS if len(W.pool(I, a)) >= W.MIN_POOL]


@pytest.mark.parametrize("var", ["ME1", "ME1a", "ME1u"])
def test_natural_rule_pit_on_three_active_months(var):
    assert len(ACTIVE) >= 6
    for a, b in (ACTIVE[0], ACTIVE[len(ACTIVE) // 2], ACTIVE[-1]):
        D, days = I.d[a], np.arange(a, b)
        P = W.pool(I, a)
        Ic = MD.build(MD.corrupt_after(WORLD.F, D, np.random.default_rng(74952)), *WORLD.tabs)
        Y2 = np.where(I.tp > D, Y * np.exp(np.random.default_rng(74953).normal(0, 1, len(Y))), Y)
        r0, r1 = W.fit_month(I, Y, P, days, var), W.fit_month(Ic, Y2, P, days, var)
        assert r0["theta"].tobytes() == r1["theta"].tobytes() and r0["lam"] == r1["lam"], "θ/λ зависят от будущего (%s)" % str(D)[:10]
        assert r0["G"].tobytes() == r1["G"].tobytes() and r0["lnF"][0] == r1["lnF"][0] and r0["w"] == r1["w"], "G/прогноз дня D зависят от будущего"
        k = len(days) // 2
        Ik = MD.build(MD.corrupt_after(WORLD.F, I.d[days[k]], np.random.default_rng(74952)), *WORLD.tabs)
        r2 = W.fit_month(Ik, Y2, P, days, var)
        assert r0["lnF"][: k + 1].tobytes() == r2["lnF"][: k + 1].tobytes(), "прогнозы дней ≤ d_k зависят от сессий > d_k"


def test_full_walk_series_invariants():
    parts = W.walk(I, Y, "ME1")
    df = W.assemble(I, Y, "ME1", parts)
    act = df["active"].to_numpy()
    assert act.sum() == sum(b - a for a, b in ACTIVE) and not act[: ACTIVE[0][0]].any()
    assert (df["F"].to_numpy()[~act] == I.F0[~act]).all() and (df["F"].to_numpy()[df["theta0"].to_numpy()] == I.F0[df["theta0"].to_numpy()]).all()
    assert np.isfinite(df["F"]).all() and (df["F"] > 0).all()
    assert (df["max_tplus_train"][act] <= df["refit"][act]).all()
    assert len(set(df["refit"][act])) == len(ACTIVE)
