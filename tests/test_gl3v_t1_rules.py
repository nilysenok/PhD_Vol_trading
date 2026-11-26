"""T1-T: правило выбора на dev (карточка разд. 4): пороги условий 1–6, выбор самого простого, К2, Холм по числу вариантов ступени."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.gl3v_t1_helpers import caught, mutant, real

BASE = {"delta": 1.0, "better_years": 4, "worst_pct": 3.0, "ticker_better": 12}


def cond(R, ph=0.04, ctrl=None, neigh=None, **kw):
    return R.conditions({**BASE, **kw}, ph, ctrl, neigh)


def check_conditions(R) -> None:
    assert cond(R)["accepted"] and cond(R)["path"] == 1
    assert cond(R, delta=0.5)["c1_size"] and not cond(R, delta=0.4999)["c1_size"], "условие 1: Δ ≥ 0,5"
    assert cond(R, delta=0.3)["accepted"] is False
    c = cond(R, better_years=3, worst_pct=5.0)
    assert c["c2_years"] and c["path"] == 1, "путь 1: ≥ 3 лет из 5 и худший год ≤ 5 %"
    assert not cond(R, better_years=2, worst_pct=3.0)["c2_years"], "путь 1: 2 лучших года — мало"
    assert not cond(R, worst_pct=10.0)["c2_years"], "путь 1: худший год 10 % > 5 % и Δ < 2"
    p2 = cond(R, delta=2.0, better_years=1, worst_pct=15.0, ph=0.05)
    assert p2["c2_years"] and p2["path"] == 2, "путь 2: Δ ≥ 2, p Холма ≤ 0,05, худший год ≤ 15 %"
    assert not cond(R, delta=2.0, better_years=1, worst_pct=15.0, ph=0.06)["c2_years"]
    assert not cond(R, delta=2.0, better_years=1, worst_pct=16.0, ph=0.05)["c2_years"]
    assert cond(R, ticker_better=11)["c3_tickers"] and not cond(R, ticker_better=10)["c3_tickers"], "условие 3: ≥ 11 из 17"
    assert cond(R, ph=0.10)["c4_dm"] and not cond(R, ph=0.11)["c4_dm"], "условие 4: p Холма ≤ 0,10"
    assert cond(R, neigh=0.5)["c5_plateau"] and not cond(R, neigh=0.4)["c5_plateau"], "условие 5: сосед ≥ 0,5·Δ"
    assert not cond(R, delta=-1.0, neigh=0.1)["c5_plateau"], "условие 5: тот же знак (сосед −/+ при Δ < 0)"
    assert not cond(R, ctrl=0.5)["c6_control"] and cond(R, ctrl=0.49)["c6_control"], "условие 6: контроль ≥ 50 % эффекта"
    assert cond(R, ctrl=None)["c6_control"]
    assert not cond(R, ctrl=0.5)["accepted"], "принято при воспроизведении ≥ 50 % эффекта контролем"


def check_pick(R) -> None:
    from models_v2.gl3v.t1 import spec
    t = pd.DataFrame({"variant": ["K3a", "K3c", "K3e", "K3f"], "delta": [3.0, 2.8, 3.2, 2.0], "accepted": [True, True, True, False]})
    assert R.pick(t, "K3") == "K3c", "самый простой (порядок c ≺ f ≺ a ≺ d ≺ b ≺ e) в пределах 0,5 п.п. от лучшего (3,2)"
    t["delta"] = [3.0, 2.6, 3.4, 2.0]
    assert R.pick(t, "K3") == "K3a", "К3c вне 0,5 п.п. (2,6 < 2,9): выбирается простейший из оставшихся"
    t["accepted"] = False
    assert R.pick(t, "K3") is None and spec.SIMPLE["K3"][0] == "K3c"


def check_k2(R) -> None:
    keep = lambda d, pr: R.chain_keep("K2", {"delta": d, "p1_rev": pr}, {})[0]
    assert not keep(-0.5, 0.10) and keep(-0.49, 0.01) and keep(-1.0, 0.11) and keep(2.0, 0.0), \
        "К2 исключается, только если хуже на ≥ 0,5 % и обратный DM p ≤ 0,10"
    assert R.chain_keep("K1", {"delta": -9.0, "p1_rev": 0.0}, {})[0], "К1 безусловно"


def _holm(p):
    o = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


def check_holm_n(R) -> None:
    """Холм — по числу вариантов ступени (m = 4), не по числу строк программы."""
    rng = np.random.default_rng(2)
    T, ts = 300, [f"T{j}" for j in range(17)]
    d = pd.bdate_range("2018-01-01", periods=T)
    L = pd.concat([pd.DataFrame({"date": d, "ticker": t}) for t in ts], ignore_index=True)
    L["year"] = L["date"].dt.year
    L["b"] = 1.0 + 0.2 * rng.normal(size=len(L))
    for k, name in enumerate(["a1", "a2", "a3", "a4"]):
        L[name] = L["b"] - 0.02 * (k + 1) + 0.3 * rng.normal(size=len(L))
    tab = R.stage_table("K3", L, "b", ["a1", "a2", "a3", "a4"], 1, {})
    assert np.allclose(tab["p_holm"].to_numpy(), _holm(tab["p1"].to_numpy())), "Холм: m = число вариантов ступени"
    assert (tab["p_holm"] >= tab["p1"] - 1e-15).all()


CHECKS = [check_conditions, check_pick, check_k2, check_holm_n]


@pytest.mark.parametrize("chk", CHECKS, ids=[c.__name__ for c in CHECKS])
def test_rules_honest(chk):
    chk(real("rules"))


MUT = [
    ("c1_threshold_005", (('m["delta"] >= 0.5,', 'm["delta"] >= 0.05,'),), check_conditions),
    ("path1_worst_15", (('m["worst_pct"] <= 5.0', 'm["worst_pct"] <= 15.0'),), check_conditions),
    ("path1_years_2", (('m["better_years"] >= 3', 'm["better_years"] >= 2'),), check_conditions),
    ("path2_without_holm", (('and p_holm <= 0.05 and', 'and'),), check_conditions),
    ("c3_nine_tickers", (('m["ticker_better"] >= 11', 'm["ticker_better"] >= 9'),), check_conditions),
    ("c4_020", (("p_holm <= 0.10,", "p_holm <= 0.20,"),), check_conditions),
    ("c5_no_sign", (('np.sign(neigh) == np.sign(m["delta"])', "True"),), check_conditions),
    ("c6_full_effect", (('ctrl_delta >= 0.5 * m["delta"]', 'ctrl_delta >= m["delta"]'),), check_conditions),
    ("pick_no_margin", (('ok["delta"].max() - 0.5', 'ok["delta"].max() - 0.0'),), check_pick),
    ("k2_threshold_zero", (('m["delta"] <= -0.5', 'm["delta"] <= 0.0'),), check_k2),
    ("k2_no_reverse_dm", (('and m["p1_rev"] <= 0.10', ""),) if False else (('bad = m["delta"] <= -0.5 and m["p1_rev"] <= 0.10',
                                                                              'bad = m["delta"] <= -0.5'),), check_k2),
    ("holm_n_program", (("ph = stats.holm(p) if len(names) > 1 else p", "ph = stats.holm(p, 36824)"),), check_holm_n),
]


@pytest.mark.parametrize("tag,repl,chk", MUT, ids=[m[0] for m in MUT])
def test_rules_mutants_caught(tag, repl, chk):
    assert caught(chk, mutant("rules", *repl, tag="rules_" + tag)), f"мутант {tag} не пойман"
