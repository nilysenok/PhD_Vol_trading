"""AMD-T1, тестировщик: проходы ступеней лестницы (AMD_PLAN разд. 3, 7.1, 8; мутации М2, М9 и быстрая часть М3).
Известные ответы: объявленная таблица ступеней (из плана, здесь выписана независимо), прямой вызов `RL.fit_r` с (потеря, λ, c, m) ступени на первом/последнем активном месяце,
вложения `choose_tie(decide = r_walk.decide)` = `r_walk.choose` (все активные месяцы, побитно), L3 = `r_walk.fit_month` / `walk_variant`; правило «2 из 3» на построенных G.
Мутанты — копии `amd_walk.py` (и при необходимости других amd_*.py) в AMD_MUT_DIR; тесты `*mut*` падают на мутанте, проходят на боевом коде.
Реальная RV t⁺ не читается (pyarrow-сторож `test_s18_amd_h.spy_on`); ничего не пишется в data/, docs/, реестр, CHECKPOINT (класс № 145)."""
import numpy as np
import pandas as pd
import pytest

import test_s18_amd_h as H

ORIG = pd.read_parquet
_c: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _env():
    H.spy_on()
    if "amd_guard" in H._cache:
        H._cache["amd_guard"].install()
    yield
    H.spy_off()
    H.restore_pandas(ORIG)


def WK():
    return H.mod("walk")


def AW():
    return H.mod("world")


def rl_rw():
    from models_v2.s18 import r_loss as RL
    from models_v2.s18 import r_walk as RW
    return RL, RW


def ctx_mem():
    if "c" not in _c:
        _c["c"] = AW().ctx("AM", AW().y_of("mem", 0))
    return _c["c"]


def active_months() -> list:
    RL, RW = rl_rw()
    c = ctx_mem()
    nb = dict(RW.month_bounds(c))
    return [(a, nb[a]) for a in nb if len(RL.pool_of("CK", c.D, c.x, a)) >= RW.MIN_POOL]


def same(p, q) -> bool:
    return p.keys() == q.keys() and all(np.array_equal(np.asarray(p[k], float), np.asarray(q[k], float), equal_nan=True) for k in p)


def month_args(a, b):
    RL, _ = rl_rw()
    c = ctx_mem()
    return RL.pool_of("CK", c.D, c.x, a), c.dp[a:b], c.x["C"].to_numpy(float)[a:b]


# ----- константы протокола: глобальная подмена правила не обходит сравнение с боевым -----

def test_mut_m3_protocol_constants_and_two_of_three_known_answer():
    WK()
    RL, RW = rl_rw()
    assert (RW.MIN_W, RW.MIN_POOL, RW.NB, RW.VAL, RW.LAMS) == (2, 630, 3, 126, (0.1, 0.01, 0.001)) and RL.GRID == RW.LAMS
    g = lambda a, b, c: {0.1: a, 0.01: b, 0.001: c}
    assert RW.decide(g([-1, 1, 1], [1, 1, 1], [1, 1, 1]), "blocks") == (0.0, {0.1: 1, 0.01: 0, 0.001: 0})          # w = 1 < 2: θ = 0
    assert RW.decide(g([-1, -1, 1], [-1, -1, 1], [1, 1, 1]), "blocks")[0] == 0.1                                     # ничья — больший λ
    assert RW.decide(g([-1, -1, 1], [-1, -1, -1], [1, 1, 1]), "blocks")[0] == 0.01                                   # больше w — выигрывает


# ----- М2: таблица ступеней и боевой путь -----

def test_mut_m2_steps_table_equals_declared_and_neighbours_differ_in_one_field():
    W = WK()
    for lam in (0.1, 0.01, 0.001):
        other = [x for x in (0.1, 0.01, 0.001) if x != lam]
        want = {"L0": ("plain", 0.0, "fixed"), "L1": ("R", 0.0, "fixed"), "L2": ("R", lam, "fixed"), "L3": ("R", lam, "blocks"), "P1": ("plain", lam, "fixed"),
                "D-l1": ("R", other[0], "fixed"), "D-l2": ("R", other[1], "fixed"), "D-m": ("Rm1", 0.0, "fixed"), "D-tie": ("R", lam, "blocks_tie")}
        assert W.steps(lam) == want
    assert W.STEPS == W.steps(W.LAM_FIX) and len(W.STEPS) == 9 and W.LAM_FIX in (0.1, 0.01, 0.001)
    S = W.STEPS
    one = lambda u, v: sum(a != b for a, b in zip(S[u], S[v]))
    for u, v in (("L0", "L1"), ("L1", "L2"), ("L2", "L3"), ("L0", "P1"), ("P1", "L2")):
        assert one(u, v) == 1, (u, v, S[u], S[v])
    assert S["L0"][0] != S["L1"][0] and S["L1"][1] != S["L2"][1] and S["L2"][2] != S["L3"][2] and S["L0"][1] != S["P1"][1] and S["P1"][0] != S["L2"][0]


FIXED = ("L0", "L1", "L2", "P1", "D-l1", "D-l2", "D-m")


def declared(s: str) -> tuple:
    """(потеря, λ) из плана разд. 3.1, независимо от таблицы модуля; D-λ — два других λ сетки по возрастанию позиции в сетке."""
    lf = WK().LAM_FIX
    other = [x for x in (0.1, 0.01, 0.001) if x != lf]
    return {"L0": ("plain", 0.0), "L1": ("R", 0.0), "L2": ("R", lf), "P1": ("plain", lf), "D-l1": ("R", other[0]), "D-l2": ("R", other[1]), "D-m": ("Rm1", 0.0)}[s]


def test_mut_m2_fit_r_receives_declared_mode_lam_c_m_on_battle_path(monkeypatch):
    W, (RL, RW) = WK(), rl_rw()
    c, (a, b) = ctx_mem(), active_months()[0]
    P = RL.pool_of("CK", c.D, c.x, a)
    clip = RL.clip_stats(c.x0_train, P)
    calls, orig = [], RL.fit_r

    def spy(V, arch, lam, cc, m, mode="R", *x, **k):
        calls.append((mode, lam, cc, m))
        return orig(V, arch, lam, cc, m, mode, *x, **k)

    monkeypatch.setattr(RL, "fit_r", spy)
    for s in FIXED:
        calls.clear()
        loss, lam = declared(s)
        W.step_parts(s, c, positions=[a])
        want_c, want_m = {"plain": (float("inf"), 1.0), "R": clip, "Rm1": (clip[0], 1.0)}[loss]
        assert calls == [(RW.LOSS_MODE[loss], lam, want_c, want_m)], (s, calls)
    for s in ("L3", "D-tie"):                                                   # правило: 3 блока × 3 λ + финальная подгонка при λ* > 0
        calls.clear()
        W.step_parts(s, c, positions=[a])
        assert len(calls) >= 9 and {m for m, *_ in calls} == {"R"} and {l for _, l, *_ in calls} >= set(RW.LAMS)


@pytest.mark.parametrize("step", FIXED)
def test_mut_m2_fixed_step_known_answer_first_and_last_month(step):
    W, (RL, RW) = WK(), rl_rw()
    c = ctx_mem()
    am = active_months()
    loss, lam = declared(step)
    for a, b in (am[0], am[-1]):
        P, days, c0 = month_args(a, b)
        cc, mm = {"plain": lambda: (float("inf"), 1.0), "R": lambda: RL.clip_stats(c.x0_train, P), "Rm1": lambda: (RL.clip_stats(c.x0_train, P)[0], 1.0)}[loss]()
        th = RL.fit_r(c.view_train(P), "CK", lam, cc, mm, RW.LOSS_MODE[loss])
        (a_, b_, r), = W.step_parts(step, c, positions=[a])
        assert (a_, b_) == (a, b) and r["active"] and r["lam"] == lam and r["c"] == cc and r["m"] == mm and r["n_train"] == len(P)
        assert np.array_equal(r["theta"], np.mean(th, axis=0)) and np.array_equal(r["C"], np.exp(RL.predict_lnc(th, c.view(days), "CK")))
        assert np.isnan(r["G"]).all() and all(np.isnan(r["w"]))             # правила нет: блоков и допуска нет


def test_steps_differ_in_result_control_of_strength():
    """Контроль силы: ступени дают разные C на одном месяце (иначе известные ответы выше не различают звенья)."""
    W = WK()
    c, (a, _) = ctx_mem(), active_months()[0]
    C = {s: W.step_parts(s, c, positions=[a])[0][2]["C"] for s in ("L0", "L1", "L2", "P1")}
    for u, v in (("L0", "L1"), ("L1", "L2"), ("L0", "P1"), ("P1", "L2")):
        assert not np.array_equal(C[u], C[v]), (u, v)


def test_inactive_month_is_cfg8_bitwise_and_not_fitted(monkeypatch):
    W, (RL, RW) = WK(), rl_rw()
    c = ctx_mem()
    nb = dict(RW.month_bounds(c))
    first = [a for a in nb if len(RL.pool_of("CK", c.D, c.x, a)) < RW.MIN_POOL][-1]            # последний неактивный месяц
    monkeypatch.setattr(RL, "fit_r", lambda *a, **k: (_ for _ in ()).throw(AssertionError("fit_r при |P| < 630")))
    for s in FIXED:
        (_, _, r), = W.step_parts(s, c, positions=[first])
        assert not r["active"] and not np.any(r["theta"]) and np.array_equal(r["C"], c.x["C"].to_numpy(float)[first:nb[first]])


# ----- М9: choose_tie при decide = r_walk.decide ≡ r_walk.choose -----

def test_mut_m9_choose_tie_with_battle_decide_equals_r_walk_choose_all_active_months():
    W, (RL, RW) = WK(), rl_rw()
    c = ctx_mem()
    for a, b in active_months():
        P = RL.pool_of("CK", c.D, c.x, a)
        t, r = W.choose_tie(c, P, "R", "blocks", RW.decide), RW.choose(c, P, "R", "blocks")
        assert t[0] == r[0] and t[1] == r[1] and t[2] == r[2], a            # λ*, w, G по блокам — побитно


def test_mut_m9_month_tie_with_battle_decide_equals_fit_month_bitwise():
    W, (RL, RW) = WK(), rl_rw()
    c, am = ctx_mem(), active_months()
    for a, b in (am[0], am[len(am) // 2], am[-1]):
        P, days, c0 = month_args(a, b)
        assert same(W.month_tie(c, P, days, c0, "R", "blocks", RW.decide), RW.fit_month(c, P, days, c0, "R", "blocks")), a


def test_mut_m9_choose_tie_uses_the_given_decide():
    W, (RL, RW) = WK(), rl_rw()
    c, (a, _) = ctx_mem(), active_months()[0]
    P = RL.pool_of("CK", c.D, c.x, a)
    lam, w, G = W.choose_tie(c, P, "R", "blocks", lambda G_, rule: (0.5, {k: 7 for k in RW.LAMS}))
    assert lam == 0.5 and w == {k: 7 for k in RW.LAMS} and G == RW.choose(c, P, "R", "blocks")[2]


def test_decide_small_known_answer_tie_goes_to_smaller_lambda():
    W, (_, RW) = WK(), rl_rw()
    g = lambda a, b, c: {0.1: a, 0.01: b, 0.001: c}
    tie = g([-1, -1, 1], [-1, -1, 1], [1, 1, 1])
    assert W.decide_small(tie, "blocks")[0] == 0.01 and RW.decide(tie, "blocks")[0] == 0.1
    tie3 = g([-1, -1, 1], [-1, -1, 1], [-1, -1, 1])
    assert W.decide_small(tie3, "blocks")[0] == 0.001 and RW.decide(tie3, "blocks")[0] == 0.1
    none = g([1, 1, 1], [-1, 1, 1], [1, 1, 1])
    assert W.decide_small(none, "blocks") == (0.0, {0.1: 0, 0.01: 1, 0.001: 0}) == RW.decide(none, "blocks")
    uniq = g([-1, -1, -1], [-1, -1, 1], [1, 1, 1])
    assert W.decide_small(uniq, "blocks") == RW.decide(uniq, "blocks")


# ----- М3 (быстрая часть): L3 = прежняя процедура -----

def test_mut_m3_l3_month_equals_r_walk_fit_month_bitwise():
    W, (RL, RW) = WK(), rl_rw()
    c, am = ctx_mem(), active_months()
    for a, b in (am[0], am[len(am) // 2], am[-1]):
        P, days, c0 = month_args(a, b)
        (_, _, got), = W.step_parts("L3", c, positions=[a])
        assert same(got, RW.fit_month(c, P, days, c0, "R", "blocks")), a


def test_mut_m3_l3_full_walk_equals_prior_walk_variant_assembled_and_has_y():
    W, (RL, RW) = WK(), rl_rw()
    from models_v2.s15 import de_e1_state as E1
    c, y = ctx_mem(), AW().y_of("mem", 0)
    df = W.walk_step("L3", c)
    ref = RW.assemble("rck", c, RW.walk_variant("rck", c, spec=("CK", "R", "blocks")))
    pd.testing.assert_frame_equal(df.reset_index(drop=True), ref.reset_index(drop=True), check_exact=True)
    assert int(df["active"].sum()) == 1549 and np.array_equal(df["rv"].to_numpy(float), y)
    assert {"F_fr", "X1_R", "F", "lam"} <= set(df.columns) and np.isfinite(df.loc[df["active"], ["F_fr", "X1_R", "F"]].to_numpy()).all()
    lam = df.loc[df["active"]].groupby("refit_R")["lam"].first()
    assert set(lam.unique()) <= {0.0, *RW.LAMS} and lam.nunique() > 1                    # правило действительно выбирает: не одно значение на все месяцы
    assert E1 is not None


def test_mut_m1b_walk_step_layers_get_y_and_fixed_walk_shape(monkeypatch):
    from models_v2.s15 import de_e1_state as E1
    from models_v2.s16 import x1_w5_gap as W5
    W, y, seen, r1, r2 = WK(), AW().y_of("mem", 0), {}, E1.run, W5.walk

    def s1(*a, **k):
        seen["e1"] = np.asarray(a[0], float).copy()
        return r1(*a, **k)

    def s2(*a, **k):
        seen["w5"] = np.asarray(a[2], float).copy()
        return r2(*a, **k)

    monkeypatch.setattr(E1, "run", s1)
    monkeypatch.setattr(W5, "walk", s2)
    c = ctx_mem()
    df = W.walk_step("L0", c)
    assert np.array_equal(seen["e1"], y) and np.array_equal(seen["w5"], y) and np.array_equal(df["rv"].to_numpy(float), y)
    act = df["active"].to_numpy()
    assert len(df) == 2198 and int(act.sum()) == 1549 and np.array_equal(df["C"].to_numpy()[~act], df["cfg8"].to_numpy()[~act])
    assert not np.array_equal(df["C"].to_numpy()[act], df["cfg8"].to_numpy()[act]) and (df.loc[act, "lam"] == 0.0).all()
