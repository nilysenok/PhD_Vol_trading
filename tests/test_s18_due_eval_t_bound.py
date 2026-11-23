"""UE, Т-В, `due_eval_t.bound_rows` (STAT_PLAN разд. 6): A_b = 100(Q_W9 − Q)/Q_b, добавка сверх RG A^ue_b = 100(Q_RG − Q)/Q_b прямо из потерь (знаменатель Q_b бустинга),
интервалы 5/95 по одному `idx_for`, 2197 без 24.02.2022, «до +3 п.п.», N из ключа. Независимый пересчёт; мутанты (№ 103, 125). `w15_bound.TOL_THR` — только в `tol()`."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_due_eval_helpers import N_UE, mutant, synth, tol  # noqa: E402
from models_v2.s18 import a_eval_stat as S  # noqa: E402
from models_v2.s18 import due_eval_t as T  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
W9, RG = "W9-U1n", "RG-e"
CAUGHT = (AssertionError, SystemExit, KeyError, ValueError)


def brows(mod=T, N=N_UE):
    s = synth()
    with tol():
        return mod.bound_rows(s["ls"], s["F"], s["tp"], N)


def pct(v):
    return float(np.percentile(v, 5)), float(np.percentile(v, 95))


def check(b, N=N_UE):
    s = synth()
    ls, day = s["ls"], np.asarray(s["tp"] == pd.Timestamp("2022-02-24"))
    assert list(b["series"]) == ["UE-x", "UE-c", "UE-k", "RG-e"] and (b["n_holm"] == N).all()
    for suf, keep in (("", np.ones(len(day), bool)), ("_2197", ~day)):
        q = {k: float(ls[k][keep].mean()) for k in ("UE-x", "UE-c", "UE-k", RG, W9, "K2", "K3")}
        idx = S.idx_for(int(keep.sum()))
        mm = lambda k: ls[k][keep][idx].mean(axis=1)
        for o in b.itertuples():
            a = {bb: 100 * (q[W9] - q[o.series]) / q[bb] for bb in ("K2", "K3")}
            amin = min(a.values())
            assert getattr(o, "A_K2" + suf) == pytest.approx(a["K2"], abs=1e-10) and getattr(o, "A_K3" + suf) == pytest.approx(a["K3"], abs=1e-10)
            assert getattr(o, "A_min" + suf) == pytest.approx(amin, abs=1e-10)
            assert getattr(o, "to3_pp" + suf) == pytest.approx(3.0 - amin, abs=1e-10)                      # «осталось» = 3 − A_min
            for bb in ("K2", "K3"):
                lo, hi = pct(100 * (mm(W9) - mm(o.series)) / mm(bb))
                assert getattr(o, "A_%s_lo90%s" % (bb, suf)) == pytest.approx(lo, abs=1e-9) and getattr(o, "A_%s_hi90%s" % (bb, suf)) == pytest.approx(hi, abs=1e-9)
                u = getattr(o, "Aue_%s%s" % (bb, suf))
                if o.series == RG:
                    assert np.isnan(u)
                    continue
                assert u == pytest.approx(100 * (q[RG] - q[o.series]) / q[bb], abs=1e-12)               # прямо из потерь, знаменатель Q_b
                lo, hi = pct(100 * (mm(RG) - mm(o.series)) / mm(bb))
                assert getattr(o, "Aue_%s_lo90%s" % (bb, suf)) == pytest.approx(lo, abs=1e-9) and getattr(o, "Aue_%s_hi90%s" % (bb, suf)) == pytest.approx(hi, abs=1e-9)


def test_known_answer_own_recount():
    check(brows())


def test_aue_is_difference_of_a_not_of_rounded_values():
    b = brows()
    o, r = b.iloc[0], b.iloc[3]
    for bb in ("K2", "K3"):
        assert o["Aue_" + bb] == pytest.approx(o["A_" + bb] - r["A_" + bb], abs=1e-10)               # алгебраически; округление ломает 1e-10


def test_2197_differs_from_full_and_n_from_argument():
    b, b10 = brows(), brows(N=10)
    assert (b["A_min_2197"] != b["A_min"]).all()                                                     # 24.02.2022 действительно выброшена
    assert (b["n_holm"] == N_UE).all() and (b10["n_holm"] == 10).all()
    assert not np.allclose(b["LN_min"], b10["LN_min"])                                               # L^N учитывает N программы


MUT = [
    ("знаменатель Q_W9 в добавке сверх RG (точка)", [("pt = 100.0 * (sub[RGE].mean() - sub[m].mean()) / sub[b].mean()", "pt = 100.0 * (sub[RGE].mean() - sub[m].mean()) / sub[W9].mean()")]),
    ("знаменатель Q_W9 в добавке сверх RG (интервал)", [("lo, hi = _pcts(100.0 * (bm[RGE] - bm[m]) / bm[b])", "lo, hi = _pcts(100.0 * (bm[RGE] - bm[m]) / sub[W9][idx].mean(axis=1))")]),
    ("A^ue как разность округлённых A", [("pt = 100.0 * (sub[RGE].mean() - sub[m].mean()) / sub[b].mean()",
                                         "pt = round(100.0 * (sub[W9].mean() - sub[m].mean()) / sub[b].mean(), 2) - round(100.0 * (sub[W9].mean() - sub[RGE].mean()) / sub[b].mean(), 2)")]),
    ("знак A^ue (RG − ряд → ряд − RG)", [("pt = 100.0 * (sub[RGE].mean() - sub[m].mean())", "pt = 100.0 * (sub[m].mean() - sub[RGE].mean())")]),
    ("до +3 по K3, не по A_min", [("o[\"to3_pp\"], o[\"to3_pp_2197\"] = GOAL_PP - o[\"A_min\"], GOAL_PP - o[\"A_min_2197\"]", "o[\"to3_pp\"], o[\"to3_pp_2197\"] = GOAL_PP - o[\"A_K3\"], GOAL_PP - o[\"A_K3_2197\"]")]),
    ("24.02.2022 не выброшена в 2197", [("keep = np.asarray(tp != E.DAY)", "keep = np.ones(len(tp), bool)")]),
    ("интервал 10/90 вместо 5/95", [("np.percentile(a, 5)), float(np.percentile(a, 95))", "np.percentile(a, 10)), float(np.percentile(a, 90))")]),
    ("N = числу строк в L^N (№ 103)", [("E.bound_rows(\"UE\", dict(ls=ls, tp=tp, N=N,", "E.bound_rows(\"UE\", dict(ls=ls, tp=tp, N=4,")]),
]


@pytest.mark.parametrize("name,pairs", MUT, ids=[m[0] for m in MUT])
def test_bound_mutants_caught(name, pairs):
    mt = mutant("due_eval_t", pairs, tag=name)
    with pytest.raises(CAUGHT):
        check(brows(mt))
