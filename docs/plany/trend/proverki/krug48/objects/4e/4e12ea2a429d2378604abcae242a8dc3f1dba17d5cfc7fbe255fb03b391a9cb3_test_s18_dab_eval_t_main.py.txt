"""AB, Т-В, `dab_eval_t.main_rows` и `verdict_r1` (STAT_PLAN разд. 2–5, 11): известный ответ (Δ, Δ %, p DM — своя формула Ньюи–Уэста, Холм 12, N программы 1105), совпадающие ряды, ветки вердикта R1 × α,
мутанты (№ 103, 125, 140, 158, 178, 193). Seeds мира 49900…; реальных данных нет."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_dab_eval_helpers import CAUGHT, N_AB, N_DR, N_UE, ctx, lag, mutant, own_dm, own_holm, tol  # noqa: E402
from s18_dab_helpers import guard  # noqa: E402,F401  (сторож боевых артефактов, autouse)
from models_v2.s18 import dab_eval_t as T  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
PAIRS = [("AB-j", "RG-e"), ("AB-j", "AB-a"), ("AB-j", "AB-b"), ("AB-j", "AB-c"), ("AB-j", "W15-DRe"), ("AB-j", "W9-U1n"), ("AB-j", "K1"), ("AB-j", "K2"), ("AB-j", "K3"), ("AB-a", "RG-e"), ("AB-b", "RG-e"),
         ("AB-c", "RG-e")]


@pytest.fixture(autouse=True)
def _tol():
    with tol():
        yield


def rows(mod=T, kind="base", N=N_AB):
    c = ctx(kind)
    return mod.main_rows(c["ls"], c["tp"], N), c


def check_known(df, c, N=N_AB):
    ls, n = c["ls"], c["n"]
    assert list(df["rid"]) == ["R%d" % i for i in range(1, 13)]
    assert [(o.series, o.base) for o in df.itertuples()] == PAIRS                               # h против b, не наоборот (№ 125, 140)
    pdm = []
    for o in df.itertuples():
        h, b = ls[o.series], ls[o.base]
        assert o.n == n
        assert o.delta_abs == pytest.approx(h.mean() - b.mean(), abs=1e-14)
        assert o.delta_pct == pytest.approx(100 * (h.mean() / b.mean() - 1), abs=1e-10)         # база процента — Q_b
        assert o.p_dm == pytest.approx(own_dm(b, h, lag(n)), rel=1e-9, abs=1e-300)
        assert (o.p_dm < 0.5) == (o.delta_abs < 0)                                              # «h лучше b»: минус — лучше; не 1 − p обратной строки (№ 193)
        assert o.p_N == pytest.approx(min(1.0, N * o.p_dm), rel=1e-12)
        pdm.append(o.p_dm)
    assert np.allclose(df["p_holm12"], own_holm(pdm, 12), rtol=1e-9, atol=0)                    # Холм внутри 12, не N
    assert (df["n_holm"] == N).all()


def test_known_answer_strong_world_small_p():
    df, c = rows(kind="strong")
    check_known(df, c)
    assert df["p_dm"].iloc[0] < 0.01 and df["delta_abs"].iloc[0] < 0 and df["p_N"].iloc[0] > df["p_dm"].iloc[0]       # мир различает Холм 12 и N: p малы
    assert (df["p_holm12"] < 1.0).any()


def test_known_answer_and_pair_table():
    df, c = rows()
    check_known(df, c)
    assert "n = %d" % N_AB in df["family_b"].iloc[0] and "12 строк" in df["family_a"].iloc[0]
    assert not any(k in df.columns for k in ("verdict", "confirmed_05", "confirmed_10", "confirmed_01", "nominal_05")) and not any(k.startswith("nominal_") for k in df.columns)
    assert not df["coincide"].any() and df["p_spa_c"].notna().iloc[0] and df["p_spa_c"].iloc[1:].isna().all()     # SPA — только у R1
    assert set(df["team"]) == {"AB"}
    assert df["method_N"].iloc[0].startswith("Холм N") and (df["method_N"].iloc[1:].str.startswith("Бонферрони N")).all()


def test_verdict_only_in_r1_with_phrase_and_no_confirmed():
    df, _ = rows()
    for col in ("verdict_ab", "verdict_ab_10", "verdict_ab_01"):
        assert df[col].iloc[0].endswith(T.PHRASE) and (df[col].iloc[1:] == "").all()
        assert "подтвержд" not in df[col].iloc[0].replace(T.PHRASE, "").lower()
    r1 = df.iloc[0]
    for a, s in ((0.05, ""), (0.10, "_10"), (0.01, "_01")):
        assert df["verdict_ab" + s].iloc[0] == T.verdict_r1(r1["delta_pct"], r1["p_dm"], r1["p_N"], r1["p_spa_c"], a, N_AB)


def test_coincident_series_one_row_nan_p_one_in_holm():
    c = ctx()
    ls2 = dict(c["ls"], **{"AB-a": c["ls"]["AB-j"].copy()})
    df = T.main_rows(ls2, c["tp"], N_AB)
    o = df[df["rid"] == "R2"].iloc[0]
    assert o["coincide"] and o["delta_abs"] == 0 and o["delta_pct"] == 0 and o["lo90_pct"] == o["hi90_pct"] == 0
    assert np.isnan(o["p_dm"]) and np.isnan(o["p_boot"]) and np.isnan(o["p_N"]) and o["p_boot_note"] == T.SAME
    assert o["p_holm12"] == 1.0                                                                   # не отвергается, не выброшена и не 0
    assert df["coincide"].sum() == 1
    p = [1.0 if o.coincide else own_dm(ls2[o.base], ls2[o.series], lag(c["n"])) for o in df.itertuples()]
    assert np.allclose(df["p_holm12"], own_holm(p, 12), rtol=1e-9)
    assert np.isclose(df["p_holm12"].iloc[0], own_holm(p, 12)[0])                                 # соседние строки считаются с p = 1, а не без строки


def test_all_ab_rows_coincide_when_estimates_zero():
    c = ctx("zero")
    df = T.main_rows(c["ls"], c["tp"], N_AB)
    for rid in ("R1", "R2", "R3", "R4", "R10", "R11", "R12"):
        o = df[df["rid"] == rid].iloc[0]
        assert o["coincide"] and o["delta_abs"] == 0 and np.isnan(o["p_dm"]) and o["p_holm12"] == 1.0
    assert df["verdict_ab"].iloc[0].startswith("совместное согласование пользы не показало")


V = [  # delta, p_dm, p_N, p_spa, alpha, начало вердикта
    (0.0, float("nan"), float("nan"), float("nan"), 0.05, "совместное согласование пользы не показало"),
    (0.5, 0.01, 0.01, 0.01, 0.05, "совместное согласование пользы не показало"),
    (-1.0, 0.20, 0.01, 0.01, 0.05, "численно лучше RG-e, номинально не значимо"),
    (-1.0, 0.01, 0.50, 0.01, 0.05, "номинально значимо, после поправки на поиск (N 1105) не значимо"),
    (-1.0, 0.01, 0.01, 0.50, 0.05, "номинально значимо, после поправки на поиск (N 1105) не значимо"),
    (-1.0, 0.01, 0.01, 0.01, 0.05, "значимо и после поправки на поиск (N 1105)"),
    (-1.0, 0.07, 0.50, 0.01, 0.05, "численно лучше RG-e, номинально не значимо"),
    (-1.0, 0.07, 0.50, 0.01, 0.10, "номинально значимо, после поправки на поиск (N 1105) не значимо"),
    (-1.0, 0.07, 0.07, 0.07, 0.10, "значимо и после поправки на поиск (N 1105)"),
    (-1.0, 0.05, 0.001, 0.001, 0.05, "численно лучше RG-e, номинально не значимо"),               # p = α — граница строгая
    (-1.0, 0.012, 0.009, 0.009, 0.01, "численно лучше RG-e, номинально не значимо"),
    (-1.0, 0.005, 0.005, 0.005, 0.01, "значимо и после поправки на поиск (N 1105)"),
]


def chk_verdict(mod):
    for d, p, pn, ps, a, head in V:
        v = mod.verdict_r1(d, p, pn, ps, a, N_AB)
        assert v == "%s; %s" % (head, T.PHRASE), (d, p, pn, ps, a, v)
        assert "подтвержд" not in v.replace(T.PHRASE, "").lower()


def test_verdict_branches_all_alphas():
    chk_verdict(T)


@pytest.mark.parametrize("old,new", [("if not delta < 0:", "if delta > 0:"), ("elif not (p_n < alpha and p_spa < alpha):", "elif not (p_n < alpha or p_spa < alpha):"),
                                     ("elif not p_dm < alpha:", "elif p_dm > alpha:"), ('"номинально значимо, после поправки на поиск (N {}) не значимо".format(N)', '"номинально значимо, после поправки на поиск (N 12) не значимо"'),
                                     ('    return v + "; " + PHRASE', "    return v"), ('"значимо и после поправки на поиск (N {})".format(N)', '"подтверждено, значимо и после поправки на поиск (N {})".format(N)'),
                                     ("elif not p_dm < alpha:", "elif not p_dm <= alpha:")], ids=["delta>0", "spa_or", "p_dm_gt", "N_12", "no_phrase", "podtverzhdeno", "p_le_alpha"])
def test_verdict_mutants_caught(old, new):
    mt = mutant("dab_eval_t", [(old, new)], tag=new)
    with pytest.raises(CAUGHT):
        chk_verdict(mt)


A = 'tp, rows = pd.DatetimeIndex(tp), []\n    for rid, hid'
MAIN_MUT = [
    ("знак/обратная строка R1 (№ 125, 140)", [('("R1", "H-AB:RG", XJ, RGE, "6а", "главная")', '("R1", "H-AB:RG", RGE, XJ, "6а", "главная")')]),
    ("обратная строка R2 (b против h)", [('("R2", "AB-j:AB-a", XJ, XA, "6б", "контроль")', '("R2", "AB-j:AB-a", XA, XJ, "6б", "контроль")')]),
    ("N = числу строк (№ 103)", [(A, "tp, rows = pd.DatetimeIndex(tp), []\n    N = len(ROWS)\n    for rid, hid")]),
    ("N = максимум по ключам (№ 178)", [(A, "tp, rows = pd.DatetimeIndex(tp), []\n    N = 7000\n    for rid, hid")]),
    ("N = N ключа UE (1101)", [(A, "tp, rows = pd.DatetimeIndex(tp), []\n    N = %d\n    for rid, hid" % N_UE)]),
    ("N = N ключа DR (1091)", [(A, "tp, rows = pd.DatetimeIndex(tp), []\n    N = %d\n    for rid, hid" % N_DR)]),
    ("Холм 12 по N", [("S.holm_n(np.where(np.isfinite(p), p, 1.0), len(p))", "S.holm_n(np.where(np.isfinite(p), p, 1.0), N)")]),
    ("N по 12 (p_N = 12·p)", [('hid, h, b, ls, tp, N, spa=(blk == "6а"))', 'hid, h, b, ls, tp, 12, spa=(blk == "6а"))')]),
    ("p как 1 − p (направление наоборот, № 193)", [('    df = pd.DataFrame(rows)\n    p = df["p_dm"]', "    df = pd.DataFrame(rows)\n    df['p_dm'] = 1.0 - df['p_dm']\n    p = df[\"p_dm\"]")]),
    ("база процента не Q_b", [('    df = pd.DataFrame(rows)\n    p = df["p_dm"]', '    df = pd.DataFrame(rows)\n    df["delta_pct"] = 100 * df["delta_abs"] / df["qlike_h"]\n    p = df["p_dm"]')]),
    ("24.02.2022 выброшен", [(A, "tp, rows = pd.DatetimeIndex(tp), []\n    kp = np.asarray(tp != E.DAY)\n    ls, tp = {k: v[kp] for k, v in ls.items()}, tp[kp]\n    for rid, hid")]),
    ("Δ = Q_b − Q_h (знак)", [('    df = pd.DataFrame(rows)\n    p = df["p_dm"]', '    df = pd.DataFrame(rows)\n    df["delta_pct"] = -df["delta_pct"]\n    p = df["p_dm"]')]),
    ("p_N = N·p без min(1, ·) (Холм N одним вызовом)", [('np.minimum(1.0, N * p)', 'N * p')]),
]


@pytest.mark.parametrize("name,pairs", MAIN_MUT, ids=[m[0] for m in MAIN_MUT])
def test_main_mutants_caught(name, pairs):
    mt = mutant("dab_eval_t", pairs, tag=name)
    with pytest.raises(CAUGHT):
        for kind in ("base", "strong"):
            df, c = rows(mt, kind)
            check_known(df, c)


COIN = [("совпадение: p = 0 в Холме", "np.where(np.isfinite(p), p, 1.0)", "np.where(np.isfinite(p), p, 0.0)"),
        ("совпадение: строка выброшена из Холма (NaN)", "S.holm_n(np.where(np.isfinite(p), p, 1.0), len(p))", "S.holm_n(p, len(p))"),
        ("совпадение: Δ ≠ 0 копией", "same = bool(np.array_equal(ls[h], ls[b]))", "same = bool(np.array_equal(ls[h], ls[b])) and rid != 'R2'")]


@pytest.mark.parametrize("name,old,new", COIN, ids=[m[0] for m in COIN])
def test_coincide_mutants_caught(name, old, new):
    mt = mutant("dab_eval_t", [(old, new)], tag=name)
    c = ctx()
    ls2 = dict(c["ls"], **{"AB-a": c["ls"]["AB-j"].copy()})
    with pytest.raises(CAUGHT):
        df = mt.main_rows(ls2, c["tp"], N_AB)
        o = df[df["rid"] == "R2"].iloc[0]
        assert o["coincide"] and o["delta_abs"] == 0 and np.isnan(o["p_dm"]) and o["p_holm12"] == 1.0
        assert np.allclose(df["p_holm12"], own_holm([1.0 if x.coincide else x.p_dm for x in df.itertuples()], 12))
