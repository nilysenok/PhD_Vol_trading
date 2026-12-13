"""UE, Т-В, `due_eval_t.years` (STAT_PLAN разд. 8): Σ c_p = Δ, вклад 24.02.2022, «без 22 лучших» — СВОИ даты UE-x (наибольшее l_b − l_UE-x), не худшие, не по |g|, не даты Ж-306;
строки R1–R3 «все даты / без 24.02.2022 / без 22 лучших» с интервалом и p DM — независимый пересчёт (собственный Ньюи–Уэст, `idx_for`). Мутанты."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_due_eval_helpers import mutant, own_dm, synth  # noqa: E402
from models_v2.s18 import a_eval_stat as S  # noqa: E402
from models_v2.s18 import due_eval_t as T  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
CAUGHT = (AssertionError, SystemExit, KeyError, ValueError)
DAY = pd.Timestamp("2022-02-24")
LAG = lambda n: int(math.ceil(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def top22(lb, lh):
    return set(np.argsort(-(lb - lh), kind="stable")[:22].tolist())


def check(y):
    s = synth()
    ls, F, tp = s["ls"], s["F"], s["tp"]
    n, day, lh = len(tp), np.asarray(tp == DAY), ls["UE-x"]
    for b in ("W9-U1n", "K1", "K2", "K3", "RG-e"):
        lb, qb = ls[b], float(ls[b].mean())
        dall = 100 * (lh.mean() / qb - 1)
        yb = y[y["base"] == b]
        per = yb[(yb["item"] == "period") & (yb["note"] == "period")]
        assert per["contrib_pct"].sum() == pytest.approx(dall, abs=1e-10)                              # Σ c_p = Δ
        assert yb[yb["note"] == "half"]["contrib_pct"].sum() == pytest.approx(dall, abs=1e-10)
        d = yb[yb["item"] == "day_2022-02-24"].iloc[0]
        assert d["n"] == n and d["value"] == pytest.approx(float((lh - lb)[day].sum()) / n, abs=1e-14) and d["contrib_pct"] == pytest.approx(100 * float((lh - lb)[day].sum()) / n / qb, abs=1e-10)
        nd = yb[yb["item"] == "no_day"].iloc[0]
        assert nd["n"] == n - 1 and nd["delta_pct"] == pytest.approx(100 * (lh[~day].mean() / lb[~day].mean() - 1), abs=1e-10)
        assert nd["p_dm"] == pytest.approx(own_dm(lb[~day], lh[~day], LAG(n - 1)), rel=1e-9)
        for k in (22, 110):
            kp = np.ones(n, bool)
            kp[np.argsort(-(lb - lh), kind="stable")[:k]] = False                                       # свои лучшие даты UE-x
            r = yb[(yb["item"] == "no_top_g") & (yb["key"] == str(k))].iloc[0]
            assert r["n"] == n - k and r["delta_pct"] == pytest.approx(100 * (lh[kp].mean() / lb[kp].mean() - 1), abs=1e-10)
            assert r["p_dm"] == pytest.approx(own_dm(lb[kp], lh[kp], LAG(n - k)), rel=1e-9)
    trg = np.asarray(F["UE-x"]) != np.asarray(F["RG-e"])
    for rid, b in (("R1", "RG-e"), ("R2", "UE-c"), ("R3", "UE-k")):
        lb = ls[b]
        top = np.zeros(n, bool)
        top[list(top22(lb, lh))] = True
        for item, keep in (("ci_all", np.ones(n, bool)), ("ci_no_day", ~day), ("ci_no_top22", ~top)):
            r = y[(y["rid"] == rid) & (y["item"] == item)].iloc[0]
            m = int(keep.sum())
            bm = (lh[keep] - lb[keep])[S.idx_for(m)].mean(axis=1)
            assert r["n"] == m and r["delta_pct"] == pytest.approx(100 * (lh[keep].mean() / lb[keep].mean() - 1), abs=1e-10)
            assert r["lo90_pct"] == pytest.approx(100 * np.percentile(bm, 5) / lb[keep].mean(), abs=1e-9) and r["hi90_pct"] == pytest.approx(100 * np.percentile(bm, 95) / lb[keep].mean(), abs=1e-9)
            assert r["p_dm"] == pytest.approx(own_dm(lb[keep], lh[keep], LAG(m)), rel=1e-9)
            assert r["n_trig"] == trg[keep].sum() and r["n_differ"] == (np.asarray(F["UE-x"]) != np.asarray(F[b]))[keep].sum()


def years():
    s = synth()
    return T.years(s["ls"], s["F"], s["tp"])


def test_known_answer_own_recount():
    check(years())


def test_top22_are_own_best_not_worst_not_abs_not_other_dates():
    s = synth()
    lh, lb = s["ls"]["UE-x"], s["ls"]["RG-e"]
    own, worst, absg = top22(lb, lh), set(np.argsort(lb - lh, kind="stable")[:22].tolist()), set(np.argsort(-np.abs(lb - lh), kind="stable")[:22].tolist())
    assert len(own) == 22 and own != worst and own != absg                                           # три толкования различимы на мире
    y = years()
    r = y[(y["rid"] == "R1") & (y["item"] == "ci_no_top22")].iloc[0]
    dropped = np.setdiff1d(np.arange(len(lh)), np.array([]))                                         # n = 1228 — ровно 22 исключены
    assert r["n"] == len(dropped) - 22


MUT = [
    ("22 худших вместо лучших", [("np.argsort(-(lb - lh), kind=\"stable\")[:H.TOPK]", "np.argsort((lb - lh), kind=\"stable\")[:H.TOPK]")]),
    ("22 по |g|", [("np.argsort(-(lb - lh), kind=\"stable\")[:H.TOPK]", "np.argsort(-np.abs(lb - lh), kind=\"stable\")[:H.TOPK]")]),
    ("22 даты не свои (фиксированный набор, как Ж-306)", [("np.argsort(-(lb - lh), kind=\"stable\")[:H.TOPK]", "np.arange(H.TOPK) * 7")]),
    ("24.02.2022 не исключена в «без 24.02.2022»", [("(\"ci_no_day\", \"2022-02-24\", ~day,", "(\"ci_no_day\", \"2022-02-24\", np.ones(n, bool),")]),
    ("выброшенная дата (первая строка)", [("    tp = pd.DatetimeIndex(tp)\n    base =", "    tp = pd.DatetimeIndex(tp)[1:]\n    ls = {k: v[1:] for k, v in ls.items()}\n    F = {k: v[1:] for k, v in F.items()}\n    base =")]),
    ("знак выигрыша в ранге (l_h − l_b)", [("np.argsort(-(lb - lh), kind=\"stable\")", "np.argsort(-(lh - lb), kind=\"stable\")")]),
]


@pytest.mark.parametrize("name,pairs", MUT, ids=[m[0] for m in MUT])
def test_years_mutants_caught(name, pairs):
    mt = mutant("due_eval_t", pairs, tag=name)
    s = synth()
    with pytest.raises(CAUGHT):
        check(mt.years(s["ls"], s["F"], s["tp"]))
