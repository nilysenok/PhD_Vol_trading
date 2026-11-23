"""UE, Т-В, `due_eval_t.main_rows` и `verdict_r1` (STAT_PLAN разд. 2–5): известный ответ (Δ, Δ %, p DM — своя формула Ньюи–Уэста, Холм 10, N программы 1101),
совпадающие ряды, все ветки вердикта R1 × α, мутанты (№ 103, 125, 140, 158, 178). Seeds мира — 49410…; реальных данных нет."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_due_eval_helpers import N_UE, mutant, own_dm, own_holm, synth  # noqa: E402
from models_v2.s18 import due_eval_t as T  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
CAUGHT = (AssertionError, SystemExit, KeyError, ValueError)
PAIRS = [("UE-x", "RG-e"), ("UE-x", "UE-c"), ("UE-x", "UE-k"), ("UE-x", "W15-DRe"), ("UE-x", "W9-U1n"), ("UE-x", "K1"), ("UE-x", "K2"), ("UE-x", "K3"), ("UE-c", "RG-e"), ("UE-k", "RG-e")]
LAG = lambda n: int(math.ceil(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def rows(mod=T, zero=False, N=N_UE):
    s = synth(zero)
    return mod.main_rows(s["ls"], s["tp"], N), s


def check_known(df, s, N=N_UE):
    ls, n = s["ls"], len(s["tp"])
    assert list(df["rid"]) == ["R%d" % i for i in range(1, 11)]
    assert [(o.series, o.base) for o in df.itertuples()] == PAIRS                                 # h против b, не наоборот (№ 125, 140)
    pdm = []
    for o in df.itertuples():
        h, b = ls[o.series], ls[o.base]
        assert o.delta_abs == pytest.approx(h.mean() - b.mean(), abs=1e-14)
        assert o.delta_pct == pytest.approx(100 * (h.mean() / b.mean() - 1), abs=1e-10)           # база процента — Q_b
        assert o.p_dm == pytest.approx(own_dm(b, h, LAG(n)), rel=1e-9, abs=1e-300)
        assert (o.p_dm < 0.5) == (o.delta_abs < 0)                                                # «h лучше b»: минус — лучше
        assert o.p_N == pytest.approx(min(1.0, N * o.p_dm), rel=1e-12)
        pdm.append(o.p_dm)
    assert np.allclose(df["p_holm10"], own_holm(pdm, 10), rtol=1e-9, atol=0)                      # Холм внутри 10, не N
    assert (df["n_holm"] == N).all()


def test_known_answer_and_pair_table():
    df, s = rows()
    check_known(df, s)
    assert "n = %d" % N_UE in df["family_b"].iloc[0] and "10 строк" in df["family_a"].iloc[0]
    assert not any(c in df.columns for c in ("verdict", "confirmed_05", "nominal_05"))
    assert not df["coincide"].any() and df["p_spa_c"].notna().iloc[0]                             # SPA — только у R1 (остальные NaN)
    assert df["p_spa_c"].iloc[1:].isna().all()


def test_verdict_only_in_r1_with_phrase():
    df, _ = rows()
    for col in ("verdict_ue", "verdict_ue_10", "verdict_ue_01"):
        assert df[col].iloc[0].endswith(T.PHRASE) and (df[col].iloc[1:] == "").all()


def test_coincident_series_nan_p_one_in_holm():
    df, s = rows(zero=True)
    ls = s["ls"]
    for rid in ("R1", "R2", "R3", "R9", "R10"):
        o = df[df["rid"] == rid].iloc[0]
        assert o["coincide"] and o["delta_abs"] == 0 and o["delta_pct"] == 0 and o["lo90_pct"] == o["hi90_pct"] == 0
        assert np.isnan(o["p_dm"]) and np.isnan(o["p_boot"]) and np.isnan(o["p_N"]) and o["p_boot_note"] == T.SAME
        assert o["p_holm10"] == 1.0                                                              # не отвергается, не выброшена и не 0
    assert df["verdict_ue"].iloc[0].startswith("повышение по вчерашней недооценке пользы не показало")
    p = [own_dm(ls[o.base], ls[o.series], LAG(len(s["tp"]))) if not o.coincide else 1.0 for o in df.itertuples()]
    assert np.allclose(df["p_holm10"], own_holm(p, 10), rtol=1e-9)


V = [  # delta, p_dm, p_N, p_spa, alpha, начало вердикта
    (0.0, float("nan"), float("nan"), float("nan"), 0.05, "повышение по вчерашней недооценке пользы не показало"),
    (0.5, 0.01, 0.01, 0.01, 0.05, "повышение по вчерашней недооценке пользы не показало"),
    (-1.0, 0.20, 0.01, 0.01, 0.05, "численно лучше RG-e, номинально не значимо"),
    (-1.0, 0.01, 0.50, 0.01, 0.05, "номинально значимо, после поправки на поиск (N 1101) не значимо"),
    (-1.0, 0.01, 0.01, 0.50, 0.05, "номинально значимо, после поправки на поиск (N 1101) не значимо"),
    (-1.0, 0.01, 0.01, 0.01, 0.05, "значимо и после поправки на поиск (N 1101)"),
    (-1.0, 0.07, 0.50, 0.01, 0.05, "численно лучше RG-e, номинально не значимо"),
    (-1.0, 0.07, 0.50, 0.01, 0.10, "номинально значимо, после поправки на поиск (N 1101) не значимо"),
    (-1.0, 0.07, 0.07, 0.07, 0.10, "значимо и после поправки на поиск (N 1101)"),
    (-1.0, 0.05, 0.001, 0.001, 0.05, "численно лучше RG-e, номинально не значимо"),               # p = α — граница строгая
    (-1.0, 0.012, 0.009, 0.009, 0.01, "численно лучше RG-e, номинально не значимо"),
    (-1.0, 0.005, 0.005, 0.005, 0.01, "значимо и после поправки на поиск (N 1101)"),
]


def test_verdict_branches_all_alphas():
    for d, p, pn, ps, a, head in V:
        v = T.verdict_r1(d, p, pn, ps, a, N_UE)
        assert v == "%s; %s" % (head, T.PHRASE), (d, p, pn, ps, a, v)


@pytest.mark.parametrize("old,new", [("if not delta < 0:", "if delta > 0:"), ("elif not (p_n < alpha and p_spa < alpha):", "elif not (p_n < alpha or p_spa < alpha):"),
                                     ("elif not p_dm < alpha:", "elif p_dm > alpha:"), ("(N %d) не значимо\" % N", "(N 10) не значимо\""),
                                     ("    return \"%s; %s\" % (v, PHRASE)", "    return v")])
def test_verdict_mutants_caught(old, new):
    mt = mutant("due_eval_t", [(old, new)], tag=new)
    with pytest.raises(CAUGHT):
        for d, p, pn, ps, a, head in V:
            assert mt.verdict_r1(d, p, pn, ps, a, N_UE) == "%s; %s" % (head, T.PHRASE)


MAIN_MUT = [
    ("знак/обратная строка R1 (№ 125, 140)", [("(\"R1\", \"H-UE:RG\", UX, RGE, \"6а\", \"главная\")", "(\"R1\", \"H-UE:RG\", RGE, UX, \"6а\", \"главная\")")]),
    ("N = числу строк (№ 103)", [("    tp, rows = pd.DatetimeIndex(tp), []\n    for rid", "    tp, rows = pd.DatetimeIndex(tp), []\n    N = len(ROWS)\n    for rid")]),
    ("N = максимум по ключам (№ 178)", [("    tp, rows = pd.DatetimeIndex(tp), []\n    for rid", "    tp, rows = pd.DatetimeIndex(tp), []\n    N = 7000\n    for rid")]),
    ("N = N ключа RG (1098)", [("    tp, rows = pd.DatetimeIndex(tp), []\n    for rid", "    tp, rows = pd.DatetimeIndex(tp), []\n    N = 1098\n    for rid")]),
    ("N = N ключа DR (1091)", [("    tp, rows = pd.DatetimeIndex(tp), []\n    for rid", "    tp, rows = pd.DatetimeIndex(tp), []\n    N = 1091\n    for rid")]),
    ("Холм 10 по N программы", [("S.holm_n(np.where(np.isfinite(p), p, 1.0), len(p))", "S.holm_n(np.where(np.isfinite(p), p, 1.0), N)")]),
    ("N по 10 (p_N = 10·p)", [("hid, h, b, ls, tp, N, spa=(blk == \"6а\"))", "hid, h, b, ls, tp, 10, spa=(blk == \"6а\"))")]),
    ("p как 1 − p обратной строки (№ 193)", [("    df = pd.DataFrame(rows)\n    p = df", "    df = pd.DataFrame(rows)\n    df['p_dm'] = [NAN if o.coincide else 1.0 - S.dm_nw(ls[o.base], ls[o.series], S.nw_lag(len(tp)))['p_one'] for o in df.itertuples()]\n    p = df")]),
    ("база процента не Q_b",[("    df = pd.DataFrame(rows)\n    p = df", "    df = pd.DataFrame(rows)\n    df['delta_pct'] = 100 * df['delta_abs'] / df['qlike_h']\n    p = df")]),
]


@pytest.mark.parametrize("name,pairs", MAIN_MUT, ids=[m[0] for m in MAIN_MUT])
def test_main_mutants_caught(name, pairs):
    mt = mutant("due_eval_t", pairs, tag=name)
    with pytest.raises(CAUGHT):
        df, s = rows(mt)
        check_known(df, s)


@pytest.mark.parametrize("name,old,new", [("совпадение: p = 0 в Холме", "np.where(np.isfinite(p), p, 1.0)", "np.where(np.isfinite(p), p, 0.0)"),
                                          ("совпадение: строка выброшена из Холма (NaN)", "np.where(np.isfinite(p), p, 1.0)", "p"),
                                          ("совпадение: Δ ≠ 0 копией", "delta_abs=0.0, delta_pct=0.0", "delta_abs=1e-9, delta_pct=0.0")])
def test_coincide_mutants_caught(name, old, new):
    mt = mutant("due_eval_t", [(old, new)], tag=name)
    with pytest.raises(CAUGHT):
        df, s = rows(mt, zero=True)
        for rid in ("R1", "R2", "R3", "R9", "R10"):
            o = df[df["rid"] == rid].iloc[0]
            assert o["delta_abs"] == 0 and o["p_holm10"] == 1.0
