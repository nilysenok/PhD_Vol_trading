"""AL-CORE-T, тестировщик: общий проход двух процедур `al_rule.month2` / `walk2` (S_AL_SPEC разд. 2, 3, 8; GATES_AL C.G2).
Вложения: старая в `walk2` = `r_walk.fit_month` / `walk_variant("rck")` побитно; G новой ≡ G старой; без ничьей новая = старая; в ничьей λ* = `al_spec_chk.decide_ref(G, "gbar")`, θ и C пересчитаны независимо `RL.fit_r`.
Мир — синтетика S-mem, настроечный сид r = 0 (`al_world`), ряды AM, AMT, AMP. Реальная RV t⁺ не читается; ничего не пишется (класс № 145).
Слои X1 и W5 в `assemble` — по всей ленте C: после первого изменённого месяца F, π, β новой могут отличаться и в месяцах без ничьей — сверка уровня R (C, λ, w, G, c, m, θ) и F до первого изменения.
Мутанты AL-M2, M14 — `test_s18_al_rule_mut2.py`; PIT — `test_s18_al_rule_pit.py`."""
import numpy as np
import pandas as pd
import pytest

import test_s18_al_h as H

KINDS = ("AM", "AMT", "AMP")
_c: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    H.restore()


def libs():
    from models_v2.s18 import al_spec_chk, r_loss, r_walk
    return r_walk, r_loss, al_spec_chk.decide_ref


def ctx(kind: str):
    k = ("ctx", kind, H.mid()[0])
    if k not in _c:
        w = H.real("world")
        _c[k] = w.ctx(kind, w.y_of("mem", "tune", 0))
    return _c[k]


def walk(kind: str) -> dict:
    k = ("w", kind, H.mid())
    if k not in _c:
        _c[k] = H.real("rule").walk2(ctx(kind))
    return _c[k]


def ref(kind: str):
    k = ("ref", kind, H.mid()[0])
    if k not in _c:
        RW, _, _ = libs()
        c = ctx(kind)
        _c[k] = RW.assemble("rck", c, RW.walk_variant("rck", c, spec=("CK", "R", "blocks")))
    return _c[k]


def gcols(df: pd.DataFrame, i: int) -> dict:
    return {lam: [df["G_%s_b%d" % (k, b)].iloc[i] for b in (1, 2, 3)] for lam, k in zip(H.LAMS, ("1e-1", "1e-2", "1e-3"))}


@pytest.mark.parametrize("kind", KINDS)
def test_old_in_walk2_equals_r_walk_walk_variant_assembled_bitwise(kind):
    old, r = walk(kind)["old"], ref(kind)
    pd.testing.assert_frame_equal(old[list(r.columns)].reset_index(drop=True), r.reset_index(drop=True), check_exact=True)
    assert {"tie", "lam_other"} <= set(walk(kind)["new"].columns) and len(old) == H.N


def months(kind: str) -> list:
    RW, RL, _ = libs()
    c = ctx(kind)
    out = [(a, b) for a, b in RW.month_bounds(c) if len(RL.pool_of("CK", c.D, c.x, a)) >= RW.MIN_POOL]
    return [out[0], out[len(out) // 2], out[-1]]


@pytest.mark.parametrize("kind", KINDS)
def test_month2_old_equals_fit_month_bitwise_and_g_is_computed_once(monkeypatch, kind):
    RW, RL, _ = libs()
    c, calls, orig = ctx(kind), [], RW.choose
    for a, b in months(kind):
        P, days, c0 = RL.pool_of("CK", c.D, c.x, a), c.dp[a:b], c.x["C"].to_numpy(float)[a:b]
        want = RW.fit_month(c, P, days, c0, "R", "blocks")
        with monkeypatch.context() as mp:
            mp.setattr(RW, "choose", lambda *x, **k: (calls.append(x[2:]) or orig(*x, **k)))
            calls.clear()
            res = H.real("rule").month2(c, P, days, c0)
        assert len(calls) == 1 and calls[0] == ("R", "blocks")                       # G — один вызов choose без правок
        assert H.same(res["old"], want), (kind, a)
        assert set(res["new"]) - {"tie"} == set(want) and np.array_equal(res["new"]["G"], want["G"], equal_nan=True)


@pytest.mark.parametrize("kind", KINDS)
def test_new_vs_old_per_row_known_answers_tie_flag_lambda_theta_c(kind):
    RW, RL, decide_ref = libs()
    old, new, c = walk(kind)["old"], walk(kind)["new"], ctx(kind)
    act = old["active"].to_numpy()
    r_cols = ["lam", "c", "m", "n_train", "active", "C"] + [k for k in old.columns if k.startswith(("w_", "G_", "gam_", "th_"))]
    assert act.sum() == 1549 and np.array_equal(new["active"].to_numpy(), act)
    assert np.array_equal(new["lam_other"].to_numpy(), old["lam"].to_numpy(), equal_nan=True) and np.array_equal(old["lam_other"].to_numpy(), new["lam"].to_numpy(), equal_nan=True)
    n_tie = n_chg = 0
    for a, b in RW.month_bounds(c):
        if not act[a]:
            assert np.array_equal(new["C"].to_numpy()[a:b], old["C"].to_numpy()[a:b]) and not new["tie"].iloc[a:b].any()
            continue
        G = gcols(old, a)
        assert gcols(new, a) == G or all(np.array_equal(gcols(new, a)[k], G[k]) for k in G)             # G новой ≡ G старой
        lam_o, w = decide_ref(G, "large")
        lam_n, _ = decide_ref(G, "gbar")
        assert old["lam"].iloc[a] == lam_o and new["lam"].iloc[a] == lam_n
        ok = [k for k in H.LAMS if w[k] >= 2]
        tie = bool(ok) and sum(w[k] == max(w[j] for j in ok) for k in ok) >= 2
        assert bool(new["tie"].iloc[a]) == tie and (new["tie"].iloc[a:b] == tie).all()
        n_tie += tie
        n_chg += lam_n != lam_o
        if lam_n == lam_o:
            for k in r_cols:
                assert np.array_equal(new[k].to_numpy(float)[a:b], old[k].to_numpy(float)[a:b], equal_nan=True), (kind, a, k)
        else:
            assert not np.array_equal(new["C"].to_numpy()[a:b], old["C"].to_numpy()[a:b])
    assert n_tie > 0 and n_chg > 0                                                      # контроль силы (№ 184): ничьи и изменённые λ* на этих данных есть


@pytest.mark.parametrize("kind", ("AM", "AMT"))
def test_changed_month_theta_and_c_equal_independent_refit_at_new_lambda(kind):
    import torch  # noqa: F401
    RW, RL, _ = libs()
    old, new, c = walk(kind)["old"], walk(kind)["new"], ctx(kind)
    for a, b in RW.month_bounds(c):
        if new["active"].iloc[a] and new["lam"].iloc[a] != old["lam"].iloc[a] and new["lam"].iloc[a] > 0:
            P = RL.pool_of("CK", c.D, c.x, a)
            cc, mm = RL.clip_stats(c.x0_train, P)
            th = RL.fit_r(c.view_train(P), "CK", float(new["lam"].iloc[a]), cc, mm, "R", corr=c.corr(P))
            assert new["c"].iloc[a] == cc and new["m"].iloc[a] == mm                   # c, m — по P при λ*
            assert np.array_equal(new["C"].to_numpy()[a:b], np.exp(RL.predict_lnc(th, c.view(c.dp[a:b]), "CK")))
            return
    pytest.fail("нет месяца с изменённым λ* > 0")


@pytest.mark.parametrize("kind", KINDS)
def test_f_equal_before_first_changed_month_and_active_mask_before_inclusion(kind):
    old, new = walk(kind)["old"], walk(kind)["new"]
    chg = np.flatnonzero(new["C"].to_numpy() != old["C"].to_numpy())
    first_active = int(np.flatnonzero(old["active"].to_numpy())[0])
    assert len(chg) and chg[0] >= first_active and old["d"].iloc[first_active] == pd.Timestamp("2020-08-03")
    first = int(chg[0])
    assert first >= first_active > 0                              # сверка F до включения (и до первого изменения) не пуста
    for k in ("F", "F_fr", "X1_R", "pi", "beta_gap", "C", "cfg8"):
        assert np.array_equal(new[k].to_numpy()[:first], old[k].to_numpy()[:first], equal_nan=True), k
    assert not np.array_equal(new["F"].to_numpy(), old["F"].to_numpy())             # и после изменения F действительно расходится


def test_positions_subset_equals_full_walk_rows_and_does_not_touch_others():
    RW, RL, _ = libs()
    c = ctx("AM")
    a, b = months("AM")[1]
    part = H.real("rule").walk2(c, positions=[a])
    for proc in ("old", "new"):
        full = walk("AM")[proc]
        for k in ("lam", "c", "m", "n_train", "C"):
            assert np.array_equal(part[proc][k].to_numpy(float)[a:b], full[k].to_numpy(float)[a:b], equal_nan=True), (proc, k)
    outside = np.ones(H.N, bool)
    outside[a:b] = False
    assert not part["new"]["active"].to_numpy()[outside].any()
