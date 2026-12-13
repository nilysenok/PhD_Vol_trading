"""T2-T: правило A1–A7 (`t2.rule.compare`), выбор по порядку простоты (`choose`), пороги ступеней в `chain` (карточка разд. 4).
Ряды синтетические: rv = 1, f = 1/r, потеря QLIKE(r) постоянна в ячейке (бумага, год) — D1 и выигрыш известны точно.
Мутанты правила — копии `rule` в scratchpad; мутанты порогов цепочки — правка исходного текста `chain.py` (разбор AST)."""
from __future__ import annotations

import ast

import numpy as np
import pandas as pd
import pytest

from tests.gl3v_t2_helpers import T2DIR, caught, mutant, real

YEARS, TICK = range(2017, 2022), [f"T{i:02d}" for i in range(17)]
Q = lambda r: r - np.log(r) - 1.0  # noqa: E731
R_P = 1.8


def r_for_q(q: float) -> float:
    lo, hi = 1.0, 5.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if Q(mid) < q else (lo, mid)
    return lo


def frames(rfn, trees=lambda s, y: 100) -> dict:
    """{seed: кадр} с r = rv/f из rfn(seed, i_ticker, year); 6 дат в году, на каждую бумагу."""
    out = {}
    for s in (42, 43, 44):
        rows = []
        for i, t in enumerate(TICK):
            for y in YEARS:
                r = rfn(s, i, y)
                rows += [(pd.Timestamp(y, 1, 5 + k), t, 1.0, 1.0 / r, y, trees(s, y)) for k in range(6)]
        out[s] = pd.DataFrame(rows, columns=["date", "ticker", "rv", "f", "step", "trees"])
    return out


def pair(pm=(1.0, 1.0, 1.0), m=lambda s, i, y: 0.98, trees=lambda s, y: 100, bad=()):
    """prev: q = q_p·pm[seed]; new: q = prev_q·m(seed, i, year); bad — ячейки (i, год) с r = 0,45 (F/RV = 2,22)."""
    qp = {42 + k: Q(R_P) * pm[k] for k in range(3)}
    prev = frames(lambda s, i, y: r_for_q(qp[s]))
    new = frames(lambda s, i, y: 0.45 if (i, y) in bad else r_for_q(qp[s] * m(s, i, y)), trees)
    return prev, new


def _fake_dm(p):
    return lambda L, a, b, h: {"nw": {"p1": p, "t": 2.0}, "simple": {"p1": p}}


S = [  # (имя, kwargs pair, p, ожидаемые флаги A1–A7 (подмножество))
    ("base_2pct", {}, 0.01, dict(A1=1, A2=1, A3=1, A4=1, A5=1, A6=1, A7=1)),
    ("gain_0_95pct", dict(m=lambda s, i, y: 0.9905), 0.01, dict(A1=0)),
    ("gain_1_05pct", dict(m=lambda s, i, y: 0.9895), 0.01, dict(A1=1)),
    ("half_range_6_gain_4", dict(pm=(1.0, 1.06, 0.94), m=lambda s, i, y: 0.96), 0.01, dict(A1=0, A3=1)),
    ("half_range_4_gain_4_5", dict(pm=(1.0, 1.04, 0.96), m=lambda s, i, y: 0.955), 0.01, dict(A1=1)),
    ("years_3_of_5", dict(m=lambda s, i, y: 0.97 if y in (2017, 2018, 2019) else 1.02), 0.01, dict(A2=0)),
    ("years_4_of_5", dict(m=lambda s, i, y: 0.97 if y != 2021 else 1.02), 0.01, dict(A2=1)),
    ("seed_44_worse", dict(m=lambda s, i, y: 1.01 if s == 44 else 0.9), 0.01, dict(A3=0, A1=1)),
    ("tickers_11", dict(m=lambda s, i, y: 0.95 if i < 11 else 1.01), 0.01, dict(A4=0)),
    ("tickers_12", dict(m=lambda s, i, y: 0.95 if i < 12 else 1.01), 0.01, dict(A4=1)),
    ("p_0_10", {}, 0.10, dict(A5=1)),
    ("p_0_11", {}, 0.11, dict(A5=0)),
    ("p_0_08", {}, 0.08, dict(A5=1)),
    ("trees_lt10_up", dict(trees=lambda s, y: 8 if (y == 2019 and s == 42) else 100), 0.01, dict(A6=0)),
    ("out_share_2_cells", dict(m=lambda s, i, y: 0.95, bad=((0, 2018), (1, 2018))), 0.01, dict(A6=0)),
    ("out_share_1_cell", dict(m=lambda s, i, y: 0.95, bad=((0, 2018),)), 0.01, dict(A6=1)),
    ("y2020_plus_6pct", dict(m=lambda s, i, y: 1.06 if y == 2020 else 0.9), 0.01, dict(A7=0, A1=1)),
    ("y2020_plus_4pct", dict(m=lambda s, i, y: 1.04 if y == 2020 else 0.9), 0.01, dict(A7=1)),
]


def check_rule(R, mp) -> None:
    for name, kw, p, exp in S:
        mp.setattr(R.stats, "dm", _fake_dm(p))
        prev, new = pair(**kw)
        r = R.compare(prev, new, 5, 1.0)
        got = {k: int(v) for k, v in r["A"].items()}
        assert all(got[k] == v for k, v in exp.items()), f"{name}: ожидалось {exp}, получено {got} (gain {r['gain_pct']:.3f} thr {r['thr']:.3f})"
    prev, new = pair(m=lambda s, i, y: 0.98)
    r = R.compare(prev, new, 5, 1.0)
    assert abs(r["gain_pct"] - 2.0) < 1e-9 and r["pass"] and R.simpler_equiv(r), "выигрыш = (1 − Q_нов/Q_пред)·100"
    prev, new = pair(pm=(1.0, 1.06, 0.94), m=lambda s, i, y: 0.96)
    assert abs(R.compare(prev, new, 5, 1.0)["half_range"] - 6.0) < 1e-9, "половина размаха D1 предыдущей ступени по трём зёрнам, %"


def test_rule_honest(monkeypatch):
    check_rule(real("rule"), monkeypatch)


_C = 'r = {"gain_pct"'
RULE_MUT = [
    ("thr_without_half_range", ('"thr": max(thr, half_range)', '"thr": thr')),
    ("half_range_without_0_5", ("half_range = 0.5 * 100.0 *", "half_range = 100.0 *")),
    ("gain_base_swapped", ("evalq.rel_adv(float(dn.mean()), float(dp.mean()))", "evalq.rel_adv(float(dp.mean()), float(dn.mean()))")),
    ("A2_three_years", ('r["years_better"] >= 4', 'r["years_better"] >= 3')),
    ("A3_any_seed", ('all(g > 0 for g in r["seeds_gain"])', 'any(g > 0 for g in r["seeds_gain"])')),
    ("A4_eleven_tickers", ('r["tickers_better"] >= 12', 'r["tickers_better"] >= 11')),
    ("A5_threshold_0_05", ('r["p_nw1"] <= 0.10', 'r["p_nw1"] <= 0.05')),
    ("A5_strict", ('r["p_nw1"] <= 0.10', 'r["p_nw1"] < 0.10')),
    ("A6_out_3pp", ("(out_n - out_p) <= 2.0", "(out_n - out_p) <= 3.0")),
    ("A6_trees_slack", ("sm_n <= sm_p", "sm_n <= sm_p + 1")),
    ("A7_10pct", ('r["q2020_ratio"] <= 1.05', 'r["q2020_ratio"] <= 1.10')),
    ("A7_0pct", ('r["q2020_ratio"] <= 1.05', 'r["q2020_ratio"] <= 1.00')),
]


@pytest.mark.parametrize("tag,repl", RULE_MUT, ids=[m[0] for m in RULE_MUT])
def test_rule_mutants_caught(tag, repl, monkeypatch):
    assert caught(check_rule, mutant("rule", repl, tag="rl_" + tag), monkeypatch), f"мутант {tag} не пойман"


def check_choose(R, mp) -> None:
    mp.setattr(R.stats, "dm", _fake_dm(0.01))
    names = R.ORDER["X3"]

    def run(**q):
        prev, _ = pair()
        cands = {n: pair(m=lambda s, i, y, v=v: v)[1] for n, v in q.items()}
        return R.choose(names, prev, cands, 5, 1.0)

    assert run(X3c=0.98, X3a=0.965, X3b=0.975)[0] == "X3a", "сложнее простейшего принимается при выигрыше ≥ 1,0 % над ним"
    assert run(X3c=0.98, X3a=0.973, X3b=0.99)[0] == "X3c", "выигрыш над простейшим 0,7 % < 1,0 % — остаётся простейшая"
    assert run(X3c=0.995, X3a=0.98)[0] == "X3a", "первый прошедший A1–A7 по порядку простоты"
    w, vp, vw = run(X3c=0.995, X3a=0.996)
    assert w is None and vw == {} and not vp["X3c"]["pass"], "никто не прошёл — ступень не принимается"
    assert R.ORDER == {"X3": ("X3c", "X3a", "X3b"), "X4": ("X4a", "X4b"), "X6": ("X6a", "X6b"), "X5": ("S1", "S2", "S4", "S3")}


def test_choose_honest(monkeypatch):
    check_choose(real("rule"), monkeypatch)


CH_MUT = [("threshold_over_winner_0_5", ("compare(cands[win], cands[n], h, 1.0)", "compare(cands[win], cands[n], h, 0.5)")),
          ("always_replace", ('if c["pass"]:  # выигрыш', "if True:  # выигрыш")),
          ("last_passed", ("win, vs_win = passed[0], {}", "win, vs_win = passed[-1], {}")),
          ("order_x5", ('"X5": ("S1", "S2", "S4", "S3")', '"X5": ("S1", "S2", "S3", "S4")'))]


@pytest.mark.parametrize("tag,repl", CH_MUT, ids=[m[0] for m in CH_MUT])
def test_choose_mutants_caught(tag, repl, monkeypatch):
    assert caught(check_choose, mutant("rule", repl, tag="ch_" + tag), monkeypatch), f"мутант {tag} не пойман"


EXPECT_THR = {"X1d": 0.5, "X2b": 0.5, "X3": 1.0, "X4": 1.0, "X6": 1.0, "X5": 1.0}


def chain_stages(src: str) -> tuple:
    """(stage → порог из self.decide(...), множество стадий self.report_only(...)) по тексту chain.py."""
    dec, rep = {}, set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.args and isinstance(n.args[0], ast.Constant):
            if n.func.attr == "decide":
                dec[n.args[0].value] = ast.literal_eval(n.args[4])
            elif n.func.attr == "report_only":
                rep.add(n.args[0].value)
    return dec, rep


def check_chain_src(src: str) -> None:
    dec, rep = chain_stages(src)
    assert dec == EXPECT_THR, f"пороги ступеней цепочки: {dec} ≠ карточка {EXPECT_THR}"
    assert rep == {"X1a", "X2a"}, "обязательные ступени X1a, X2a принимаются независимо от знака"
    assert '"ok": bool(gi >= 1.0 and stab <= 1.0)' in src, "X4b: условия 4.3 (i) ≥ 1,0 % и (ii) ≤ 1,0 %"


CHAIN_MUT = [('{"X2b": sb}, 0.5)', '{"X2b": sb}, 1.0)'), ('{"X1d": s1}, 0.5)', '{"X1d": s1}, 1.0)'), ('ser, cands, 1.0)\n        return (specs[w], cands[w], w) if w else (sp, ser, sid)\n\n    def stage_x4',
             'ser, cands, 1.1)\n        return (specs[w], cands[w], w) if w else (sp, ser, sid)\n\n    def stage_x4'),
             ('self.report_only("X2a", ser, sa)', 'self.decide("X2a", ("X2a",), ser, {"X2a": sa}, 1.0)'), ("gi >= 1.0 and stab <= 1.0", "gi >= 1.0 and stab <= 2.0")]


def test_chain_thresholds_honest():
    check_chain_src((T2DIR / "chain.py").read_text(encoding="utf-8"))


@pytest.mark.parametrize("old,new", CHAIN_MUT, ids=["x2b_thr", "x1d_thr", "x3_thr", "x2a_not_mandatory", "x4b_stability"])
def test_chain_thresholds_mutants_caught(old, new):
    src = (T2DIR / "chain.py").read_text(encoding="utf-8")
    assert src.count(old) == 1, old
    assert caught(check_chain_src, src.replace(old, new)), "мутация порога цепочки не поймана"
