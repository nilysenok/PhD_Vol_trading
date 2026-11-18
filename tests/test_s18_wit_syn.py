"""W14-IT, тестировщик: синтетика допуска `wit_syn` (P7, P9, P10; классы № 187/198). `repeat(step="gt")` = `wgt_syn.repeat` побитно; η, α, κ — путь контроля `E1.run` + W5; истина согласована с путём выпуска; ITSolverError — провал A-F с датой;
реальная RV, π, η, α, κ из `rck` не читаются. Seeds — 94400–94499 (сторож); проверочные 94700–94999 не вызываются."""
import math

import numpy as np
import pandas as pd
import pytest

import s18_wit_helpers as H

S, T, K, GS = H.S, H.T, H.K, H.GS
_R = {}


@pytest.fixture(autouse=True)
def _guard(monkeypatch):
    real = S.repeat

    def guarded(inp, k, world, seed, step="it"):
        H.seed_ok(seed)
        return real(inp, k, world, seed, step)
    monkeypatch.setattr(S, "repeat", guarded)
    before = H.real_state()
    yield
    assert H.real_state() == before and T.ALLOW_REAL_IT[0] is False


def rep(w, seed, step="it"):
    if (w, seed, step) not in _R:
        _R[(w, seed, step)] = S.repeat(H.inp(), 2, w, seed, step)
    return _R[(w, seed, step)]


@pytest.mark.parametrize("w,seed", [("a", 94440), ("c", 94441)])
def test_repeat_gt_branch_equals_wgt_syn_repeat_bitwise_all_fields(w, seed):
    a, b = rep(w, seed, "gt"), GS.repeat(H.inp(), 2, w, seed, True)
    assert H.eq(a, b), "wit_syn.repeat(step=gt) = wgt_syn.repeat по всем полям"
    assert S.make is GS.make and S.ctrl is GS.ctrl and S.pi_star is GS.pi_star, "миры — wgt_syn без правки"


def test_repeat_it_fields_known_properties():
    r = rep("a", 94442)
    assert r["finite"] and "it" in r["e"] and "it" in r["q"] and "gt" not in r["e"] and r["k"] == 2
    assert 0.0 < r["mult"] <= 1.0 + 1e-12, "|u* − u_q| ≤ |u_GT − u_q| (CARD разд. 2.4 (а))"
    assert r["n_qpi"] == 0 and 1 <= r["it_med"] <= r["it_max"] <= 200 and 0.005 - 1e-12 <= r["pi_lo"] and r["pi_hi"] <= 0.995 + 1e-12
    assert np.isfinite(r["c"]) and abs(r["c"] - 100.0 * (r["q"]["it"] / r["q"]["ctrl"] - 1.0)) <= 1e-12


def test_truth_consistent_with_issue_path_and_measures_recomputed_independently():
    """Урок № 187/198: F* = выпуск при π ≡ π* с β*·gap; оракул F^or и F^½ — тот же выпуск (B̃, C̃, κ^syn контроля), поэтому e(F^or) в мире (а) — шум округления, а меры пересчитаны своим кодом."""
    i, seed = H.inp(), 94443
    r, m = rep("a", seed), GS.make("a", H.inp(), 2, seed)
    c = GS.ctrl(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], i["gap"])
    ps = np.where(np.asarray(i["s"]) == 0, 0.75, 0.30)
    Fs = np.exp((1 - ps) * np.log(m["Bt"]) + ps * np.log(m["Ct"]) + 0.10 * np.asarray(i["gap"], float))
    assert np.allclose(m["Fstar"], Fs, rtol=1e-14, atol=0) and np.allclose(m["Y"], Fs * m["Z"], rtol=1e-14, atol=0)

    def issue(pi):
        X = np.exp((1 - pi) * np.log(m["Bt"]) + pi * np.log(m["Ct"]))
        return np.where(c["on"], X * np.exp(c["kappa"]), X)
    e = lambda F: float(np.mean((Fs / F) - np.log(Fs / F) - 1.0))
    o = T.pass_(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], c["kappa"], c["on"], c["eta"], c["a0"], c["a1"])
    for name, F in (("half", issue(np.full(len(Fs), 0.5))), ("or", issue(ps)), ("ctrl", c["F"]), ("it", o["F"]), ("p01", issue(np.where(np.asarray(i["s"]) == 0, 0.0, 1.0)))):
        assert abs(r["e"][name] - e(F)) <= 1e-12 * max(1.0, abs(e(F))), name
    assert r["e"]["or"] < 0.02 and r["e"]["half"] > r["e"]["or"], "оракул в мире (а) — малая ошибка: κ^syn контроля и β* согласованы (≠ F^or на другом уровне)"
    assert abs(r["q_or"] - float(np.mean(m["Z"] - np.log(m["Z"]) - 1.0))) <= 1e-12


def test_eta_alpha_kappa_passed_to_it_pass_are_control_E1_run_and_w5_bitwise(monkeypatch):
    i, seed = H.inp(), 94444
    seen = []
    orig = T.pass_
    monkeypatch.setattr(T, "pass_", lambda *a, **kw: seen.append(a) or orig(*a, **kw))
    S.repeat(i, 2, "a", seed)
    m = GS.make("a", i, 2, seed)
    c = K.E1.run(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"])
    cs = GS.ctrl(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], i["gap"])
    Y, B, C, s, d, tp, kappa, on, eta, a0, a1, step = seen[0]
    assert step == "it" and np.array_equal(eta, c["eta"], equal_nan=True) and np.array_equal(a0, c["a0"]) and np.array_equal(a1, c["a1"]), "η, α — выход E1.run контроля побитно"
    assert np.array_equal(kappa, cs["kappa"]) and np.array_equal(on, cs["on"]) and np.array_equal(Y, m["Y"]) and np.array_equal(B, m["Bt"]) and np.array_equal(C, m["Ct"])


def test_it_pass_output_arrays_are_the_inputs_eta_a0_a1():
    m = H.mini(n=60, seed=94445)
    o = H.call(T, m)
    assert np.array_equal(o["eta"], m["eta"], equal_nan=True) and np.array_equal(o["a0"], m["a0"]) and np.array_equal(o["a1"], m["a1"])


def test_solver_error_is_recorded_as_A_F_failure_with_date_not_silent(monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(T, "MAXIT", 1)
        r = S.repeat(H.inp(), 2, "a", 94446)
    assert r["finite"] is False and set(r["error"]) == {"d", "j", "msg"} and r["error"]["d"][:2] == "20" and r["error"]["j"] is not None and "не сошёлся" in r["error"]["msg"]
    assert math.isnan(r["e"]["it"]) and math.isnan(r["q"]["it"]) and math.isnan(r["c"]) and "mult" not in r
    ok = S.repeat(H.inp(), 2, "a", 94446)
    assert ok["finite"] is True and "error" not in ok


def test_summarize_wrapper_renames_gt_to_it_known_answer():
    e = dict(half=1.0, ctrl=0.5, it=0.2, p00=0.9, p01=0.9, p10=0.9, p11=0.9)
    e["or"] = 0.0
    reps = [dict(e=dict(e), q=dict(e)), dict(e=dict(e, it=0.4), q=dict(e, it=0.4))]
    s = S.summarize(reps)
    assert abs(s["share_it"] - 0.7) <= 1e-15 and abs(s["mean"]["it"] - 0.3) <= 1e-15 and "gt" not in s["mean"] and "share_gt" not in s and abs(s["share_ctrl"] - 0.5) <= 1e-15
    assert abs(s["pure_e"] - 0.9) <= 1e-15 and s["n"] == 2 and abs(S.summarize(reps, "q")["share_it"] - 0.7) <= 1e-15


def test_inputs_syn_and_repeat_do_not_read_real_rv_or_rck_columns(monkeypatch):
    seen, orig = [], pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda p, *a, **kw: seen.append((str(p), kw.get("columns"))) or orig(p, *a, **kw))
    K.inputs_syn()
    n_inputs = len(seen)
    S.repeat(H.inp(), 2, "a", 94447)
    assert n_inputs > 0 and not any(c is not None and "rv" in c for _, c in seen)
    rck = [c for p, c in seen if "rck" in p]
    assert rck and all(c is not None and set(c) <= {"d", "t_plus", "C"} for c in rck), "из rck — только d, t⁺, C (без rv, π, η, α, κ)"
    assert not [p for p, c in seen[n_inputs:] if "rck" in p or "/R/" in p], "repeat реальных рядов не читает"


def test_inputs_syn_has_no_rv_key_and_real_columns_are_not_in_world():
    i = H.inp()
    assert set(i) == {"d", "tp", "B", "s", "C", "gap"} and not isinstance(i["B"], K.RealRV) and len(i["d"]) == 2198
    m = GS.make("a", i, 2, 94448)
    assert not isinstance(m["Y"], K.RealRV)


def test_null_world_b_repeat_runs_with_it_key_and_finite_c():
    r = rep("b", 94449)
    assert r["finite"] and np.isfinite(r["c"]) and r["n_qpi"] == 0 and "it" in r["e"]


@pytest.mark.parametrize("w", ["g_inj", "g_stress", "g_cal"])
def test_diagnostic_worlds_are_finite_with_solver_converged(w):
    r = rep(w, 94450)
    assert r["finite"] and "error" not in r and r["it_max"] <= 200
