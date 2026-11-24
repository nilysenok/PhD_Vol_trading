"""AB, Т-А2: метка RG в `dab_rule.build` — `drg_rule.labels` по rv (синтетика Y), а не по F(a, b); от (a, b) и вида ряда не зависит (CARD разд. 2.3, 9 «метка», GATES_KA2 G2).
Эталон — независимая реализация правила `indep_labels` (RV сессии d > квантиль 2/3 по парам t⁺ < d, ≥ 60 пар, строго)."""
from __future__ import annotations

import numpy as np
import pytest
import s18_dab_rule_helpers as X

from models_v2.s18 import dab_rule as R

guard = X.guard
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def spike_world(W):
    """Y2: пара k с t⁺_k = d_i раздута так, что метка строки i меняется с «не верх» на «верх» (i ≥ 70)."""
    exp = X.indep_labels(W["d"], W["tp"], W["Y"])
    i = next(i for i in range(70, len(exp)) if not exp[i])
    Y2 = W["Y"].copy()
    Y2[i - 1] = W["Y"].max() * 5.0
    return i, Y2


def scen_label(mod) -> None:
    W = X.world()
    Ms, d, tp, Y = W["Ms"], W["d"], W["tp"], W["Y"]
    exp = X.indep_labels(d, tp, Y)
    assert exp.sum() >= 10 and exp.sum() < len(exp) - 60 and (exp == W["top"]).all(), "эталон метки ≠ drg_rule.labels на игрушке"
    big = lambda kind, pr: np.full(2 if kind == "j" else 1, 0.9)                                  # noqa: E731
    with X.mp():
        runs = {"fit": mod.build(d, tp, Y, Ms), "x0": mod.build(d, tp, Y, Ms, x_of=X.zero_x), "x09": mod.build(d, tp, Y, Ms, x_of=big)}
        i, Y2 = spike_world(W)
        exp2 = X.indep_labels(d, tp, Y2)
        assert exp2[i] and not exp[i], "Y2 не меняет метку строки %d" % i
        fr2 = mod.build(d, tp, Y2, Ms, x_of=X.zero_x)
    for nm, fr in runs.items():
        for k in R.IDS:
            t = fr[k]["top"].to_numpy()
            assert t.dtype == bool and (t == exp).all(), "%s: %s метка ≠ правило по Y" % (nm, k)
    assert not np.array_equal(runs["fit"]["AB-j"]["F"].to_numpy(), runs["x09"]["AB-j"]["F"].to_numpy()), "F не зависит от (a, b) — проверка метки вырождена"
    for k in R.IDS:
        assert (fr2[k]["top"].to_numpy() == exp2).all() and fr2[k]["top"].iloc[i], "%s: метка не следует за RV пары (строка %d)" % (k, i)


def test_label_honest():
    scen_label(R)


def test_label_rows_follow_labels_of_rv_not_of_forecast():
    """Метка ≠ метке по ряду прогноза: на F той же процедуры правило даёт иное множество «верх» (иначе мутант «метка по F» не отличим)."""
    W = X.world()
    by_f = X.indep_labels(W["d"], W["tp"], W["D"]["RG"])
    assert (by_f != W["top"]).sum() >= 5


MUT = [
    ("label_by_F", [('GR.labels(d, tp, rv)["top"] if top is None', 'GR.labels(d, tp, C.path(Ms, np.zeros(len(rv), bool))["F"])["top"] if top is None')]),
    ("label_future_rv", [('GR.labels(d, tp, rv)["top"] if top is None', 'GR.labels(d, tp, np.r_[rv[1:], rv[-1]])["top"] if top is None')]),
    ("label_by_fitted_F_in_build", [('        fr["d"], fr["t_plus"], fr["rv"] = d, tp, rv\n', '        fr["d"], fr["t_plus"], fr["rv"] = d, tp, rv\n        fr["top"] = GR.labels(d, tp, fr["F"].to_numpy(np.float64))["top"]\n')]),
]


@pytest.mark.parametrize("tag,pairs", MUT, ids=[m[0] for m in MUT])
def test_mutant_caught(tag, pairs):
    X.caught(scen_label, pairs, tag)
