"""AM-SYN, тестировщик (Y.G3, Y.G4): синтетический допуск S_AM_SPEC разд. 5. Известные ответы считает код теста по формулам спецификации
(независимо от `am_syn.lnM`, `g_s`, `plan`, `admission`, `rows_of`); тесты не пишут в `data/`, `docs/`, боевой CHECKPOINT."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch  # noqa: F401

import test_s18_am_walk_h as H
from models_v2.s18 import am_syn as AS
from models_v2.s18 import am_walk as AW
from models_v2.s18 import iv_syn as IS
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_reg as RR

GRID = (0.0, 0.5, 1.0, 2.0, 3.0)
_noise0, _ell0 = IS.noise, RL.ell
ACT = (H.dates() >= pd.Timestamp("2020-08-03"))


def ln_m(kind, th):
    """ln 𝓜_CK(θ; признаки kind) по формуле спецификации из столбцов признаков (θ = γ_c, γ_p, θ_c0, θ_p0, θ_c1, θ_p1)."""
    f = AW.feat(kind).reindex(H.dates())
    c8 = np.asarray(H.stub().x["C"], float)
    xc, xp = np.log(f["Hc"] / (f["sc"] * c8)), np.log(f["Hp"] / (f["sp"] * c8))
    zc, zp = np.log(f["c"] / f["c_m"]), np.log(f["p"] / f["p_m"])
    ec, ep = th[0] * xc + th[2] + th[4] * zc, th[1] * xp + th[3] + th[5] * zp
    return np.log(1.0 + f["sc"] * np.expm1(ec) + f["sp"] * np.expm1(ep)).to_numpy(float)


def pi() -> np.ndarray:
    return np.asarray(H.stub().lv.pi, float)


def g_own(k):
    th = (1.0, 1.0, 0.0, 0.0, k, k)
    r = np.exp(pi() * (ln_m("AM", th) - ln_m("AMT", th)))[ACT]
    return float(np.mean(r - np.log(r) - 1.0))


def qor_own(reps=8):
    return float(np.mean([np.mean((z - np.log(z) - 1.0)[ACT]) for z in (H.noise(r) for r in range(reps))]))


def pick_own(qor, frac, gs):
    for k in GRID:
        if gs[k] >= frac * qor:
            return k
    return 3.0


# ---- Z ----

def z_ok(reps=8) -> bool:
    return all(np.array_equal(AS.noise_of(r), _noise0(np.random.default_rng(np.random.SeedSequence([20261113, 268, r])), 2198, "cal")) for r in range(reps))


def test_z_is_iv_syn_noise_with_seed_sequence_20261113_268_r():
    assert z_ok() and AS.noise_of(0).shape == (2198,)
    assert not np.array_equal(AS.noise_of(0), IS.noise(np.random.default_rng(np.random.SeedSequence([20261113, 0])), 2198, "cal"))
    assert len({AS.noise_of(r)[:5].tobytes() for r in range(8)}) == 8


def test_mutation_z_seed_or_noise_kind_is_caught(monkeypatch):
    monkeypatch.setattr(AS, "SEED", (20261113, 267))
    assert not z_ok()
    monkeypatch.undo()
    monkeypatch.setattr(AS.IS, "noise", lambda rng, n, kind="cal": _noise0(rng, n, "stress"))     # Z другого вида («стресс»)
    assert not z_ok()


# ---- g_s, Q_or, k до прохода ----

def test_g_s_and_q_or_equal_independent_formulas_for_whole_grid():
    pl = AS.plan()
    for k in GRID:
        assert pl["g_s"][k] == pytest.approx(g_own(k), rel=1e-9, abs=1e-15)
    assert pl["Q_or"] == pytest.approx(qor_own(), rel=1e-12)
    assert 0.0 < g_own(3.0) and pl["g_s"][3.0] > pl["g_s"][2.0] > pl["g_s"][1.0]


def test_k_is_chosen_by_g_s_before_any_walk(monkeypatch):
    calls = []
    monkeypatch.setattr(AS.W, "walk", lambda *a, **k: calls.append(a) or pytest.fail("plan запустил проход"))
    monkeypatch.setattr(AS, "one_rep", lambda *a, **k: pytest.fail("plan запустил повтор"))
    pl = AS.plan()
    gs = {k: g_own(k) for k in GRID}
    qo = qor_own()
    assert not calls and pl["k"] == pick_own(qo, 0.005, gs) and pl["k_real"] == pick_own(qo, 0.001, gs)
    assert pl["bound"] == (all(gs[k] < 0.005 * qo for k in GRID))


def test_choose_known_answers_smallest_k_and_boundary_k3():
    gs = {0.0: 0.001, 0.5: 0.004, 1.0: 0.005, 2.0: 0.01, 3.0: 0.02}
    assert AS.choose(1.0, 0.005, gs) == (1.0, False)       # ровно 0,5 % — достаточно (≥)
    assert AS.choose(1.0, 0.0050001, gs) == (2.0, False)
    assert AS.choose(1.0, 0.001, gs) == (0.0, False)
    assert AS.choose(1.0, 0.5, gs) == (3.0, True)           # нет k — максимум в границах, без перемасштабирования


def test_mutation_selection_threshold_shifted_is_caught(monkeypatch):
    pl0 = AS.plan()
    monkeypatch.setattr(AS, "THR", 0.015)
    assert AS.plan()["k"] != pl0["k"] and pl0["k"] == pick_own(qor_own(), 0.005, {k: g_own(k) for k in GRID})


# ---- допуск ----

def vals(share=0.5, d_amt=-1.0, d_amp=-1.0, n_am=0.0, n_amp=0.0, n_amx=0.0):
    return {"S.mem.AM.share_s": share, "S.mem.AM.dq_pct": d_amt, "S.mem.AM_vs_AMP.dq_pct": d_amp,
            "S.null.AM.dq_pct": n_am, "S.null.AMP.dq_pct": n_amp, "S.null.AMX.dq_pct": n_amx}


def test_admission_known_answers_and_boundaries():
    assert AS.admission(vals())["admitted"] is True
    assert AS.admission(vals(share=0.15))["a"] is True and AS.admission(vals(share=0.1499))["a"] is False
    assert AS.admission(vals(d_amt=0.0))["a"] is False and AS.admission(vals(d_amt=-1e-9))["a"] is True
    assert AS.admission(vals(d_amp=0.0))["a"] is False and AS.admission(vals(d_amp=-1e-9))["a"] is True
    assert AS.admission(vals(d_amt=0.5, d_amp=-1.0))["a"] is False          # AM хуже AMT, AM лучше AMP — не допуск
    for key in ("n_am", "n_amp", "n_amx"):
        assert AS.admission(vals(**{key: -0.15}))["v"] is True
        a = AS.admission(vals(**{key: -0.1501}))
        assert a["v"] is False and a["admitted"] is False
    assert AS.admission(vals(share=0.1, n_am=-1.0)) == AS.admission(vals(share=0.1, n_am=-1.0)) and AS.admission(vals(share=0.1, n_am=-1.0))["admitted"] is False
    assert (AS.SHARE_MIN, AS.NULL_MIN) == (0.15, -0.15)


def fake_rep(name, r, q, theta=0.1, ntr=100, qo=0.9):
    return dict(name=name, r=r, Q=dict(q), Qfr={k: v + 1 for k, v in q.items()}, adm={k: 0.5 for k in q}, theta={k: {"gam_c": theta, "th_c0": theta * 2} for k in q}, ntr={k: ntr for k in q}, sec={k: 1.0 for k in q}, Qo=qo, wall=1.0)


def test_rows_of_known_answer_delta_share_and_status():
    reps = [fake_rep("mem", 0, dict(AM=0.98, AMT=1.0, AMX=1.01, AMP=1.02)), fake_rep("mem", 1, dict(AM=1.00, AMT=1.0, AMX=1.03, AMP=1.04), theta=0.3)]
    g = 0.01
    r = {k: (x, s) for k, x, s in AS.rows_of("mem", reps, g)}
    qam, qamt, qamx, qamp = 0.99, 1.0, 1.02, 1.03
    assert r["S.mem.AM.dq_pct"][0] == pytest.approx(100 * (qam - qamt) / qamt) and r["S.mem.AM.dq_pct"][1] == "допуск"
    assert r["S.mem.AMX.dq_pct"][0] == pytest.approx(100 * (qamx - qamt) / qamt) and r["S.mem.AMX.dq_pct"][1] == "диагностика"
    assert r["S.mem.AM_vs_AMP.dq_pct"][0] == pytest.approx(100 * (qam - qamp) / qamp) and r["S.mem.AM_vs_AMP.dq_pct"][1] == "допуск"
    assert r["S.mem.AM.share_s"][0] == pytest.approx((qamt - qam) / g) and r["S.mem.AM.share_s"][1] == "допуск"
    assert r["S.mem.AMP.share_s"][0] == pytest.approx((qamt - qamp) / g) and r["S.mem.AMP.share_s"][1] == "диагностика"
    assert r["S.mem.AM.Q"][0] == pytest.approx(qam) and r["S.mem.AM.Q_sd"][0] == pytest.approx(np.std([0.98, 1.0], ddof=1))
    assert r["S.mem.AM.theta_last.gam_c"][0] == pytest.approx(0.2) and "S.mem.AMP.theta_last.gam_c" not in r
    assert r["S.mem.AM_vs_AMT.dq_sd_rep"][0] == pytest.approx(np.std([-2.0, 0.0], ddof=1))
    n = {k: s for k, _, s in AS.rows_of("null", [fake_rep("null", 0, dict(AM=1, AMT=1, AMX=1, AMP=1))], None)}
    assert [k for k, s in n.items() if s == "допуск"] == ["S.null.AM.dq_pct", "S.null.AMX.dq_pct", "S.null.AMP.dq_pct"] or set(k for k, s in n.items() if s == "допуск") == {"S.null.AM.dq_pct", "S.null.AMX.dq_pct", "S.null.AMP.dq_pct"}
    assert not any(k.endswith("share_s") for k in n)


# ---- write: только во временные файлы, порядок plan → run ----

@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    real = RR.CKPT
    before = real.read_bytes()
    ck = tmp_path / "CHECKPOINT.json"
    ck.write_bytes(before)
    monkeypatch.setattr(RR, "CKPT", ck)
    monkeypatch.setattr(AS, "CSV", tmp_path / "S_AM_SYN.csv")
    yield ck, tmp_path, before
    assert real.read_bytes() == before, "боевой CHECKPOINT изменён"


def fake_run_factory(order, qs):
    def fake_run(pl, reps=8):
        order.append(("run", pl["k"], pl["k_real"]))
        res = {n: [fake_rep(n, r, qs[n]) for r in range(reps)] for n in ("mem", "level", "null")}
        res["real"] = res["mem"]
        return res, 1.0
    return fake_run


QS = {"mem": dict(AM=0.99, AMT=1.0, AMX=1.0, AMP=1.0), "level": dict(AM=1.0, AMT=1.0, AMX=1.0, AMP=1.0), "null": dict(AM=1.0001, AMT=1.0, AMX=1.0, AMP=1.0)}


def test_write_plans_first_writes_key_to_tmp_checkpoint_and_csv(sandbox, monkeypatch):
    ck, tmp, before = sandbox
    order, plan0 = [], AS.plan
    monkeypatch.setattr(AS, "plan", lambda reps=8: order.append("plan") or plan0(reps))
    monkeypatch.setattr(AS, "run", fake_run_factory(order, QS))
    adm = AS.write(2)
    assert order[0] == "plan" and order[1][0] == "run" and order[1][1:] == (plan0(2)["k"], plan0(2)["k_real"])
    cp, old = json.loads(ck.read_text(encoding="utf-8")), json.loads(before.decode("utf-8"))
    assert "S.AM.SYN" in cp and {k: v for k, v in cp.items() if k != "S.AM.SYN"} == {k: v for k, v in old.items() if k != "S.AM.SYN"}     # слияние ключей: прочие не тронуты
    assert RR._dump(cp) == ck.read_text(encoding="utf-8")
    key = cp["S.AM.SYN"]
    assert key["a"] is True and key["v"] is True and adm["admitted"] is True and key["reps"] == 2
    csv = pd.read_csv(tmp / "S_AM_SYN.csv", dtype=str)
    assert list(csv.columns) == ["key", "value", "status"] and {"A.k", "A.Q_or", "S.mem.AM.dq_pct", "S.null.AMX.dq_pct"} <= set(csv["key"])
    import hashlib
    assert key["csv_sha256"] == hashlib.sha256((tmp / "S_AM_SYN.csv").read_bytes()).hexdigest()
    gs = {k: float(csv.set_index("key").loc["A.g_s.%g" % k, "value"]) for k in GRID}
    assert all(gs[k] == pytest.approx(g_own(k), rel=1e-9) for k in GRID) and float(csv.set_index("key").loc["A.k", "value"]) == key["k"]


def test_write_failed_admission_is_a_result_threshold_not_changed(sandbox, monkeypatch):
    ck, tmp, _ = sandbox
    qs = dict(QS, null=dict(AM=1.0, AMT=1.0, AMX=0.99, AMP=1.0))      # AMX на нулевом «выигрывает» 1 % — ложный выигрыш
    monkeypatch.setattr(AS, "run", fake_run_factory([], qs))
    adm = AS.write(2)
    key = json.loads(ck.read_text(encoding="utf-8"))["S.AM.SYN"]
    assert adm["v"] is False and adm["admitted"] is False and key["admitted"] is False and key["share_min"] == 0.15 and key["null_min_pct"] == -0.15


# ---- боевой путь одного повтора: Y, одинаковое включение ----

@pytest.fixture(scope="module")
def reps_out():
    seen, orig = [], AW.ctx

    def spy(kind, rv=None):
        seen.append((kind, None if rv is None else np.array(rv, float)))
        return orig(kind, rv)
    AS.W.ctx = spy
    try:
        out = {"null": AS.one_rep(("null", (0.0,) * 6, 0)), "mem": AS.one_rep(("mem", AS.theta_mem(1.0), 1))}
    finally:
        AS.W.ctx = orig
    return out, seen


def test_one_rep_y_is_f_star_times_iv_syn_noise_for_all_four_kinds(reps_out):
    out, seen = reps_out
    ys = [y for k, y in seen if y is not None and k in H.KINDS and not np.array_equal(y, np.ones(2198))]
    lnf0 = H.stub().lnf0
    y_null = np.exp(lnf0) * H.noise(0)
    y_mem = np.exp(lnf0 + pi() * ln_m("AM", AS.theta_mem(1.0))) * H.noise(1)
    assert len(ys) == 8 and all(y is not None for y in ys)
    for i, want in enumerate([y_null] * 4 + [y_mem] * 4):
        np.testing.assert_allclose(ys[i], want, rtol=1e-11)
    assert all(k for k, y in seen)


def test_one_rep_q_equals_independent_qlike_on_active_days_and_same_n_train(reps_out):
    out, _ = reps_out
    for name, y in (("null", np.exp(H.stub().lnf0) * H.noise(0)), ("mem", np.exp(H.stub().lnf0 + pi() * ln_m("AM", AS.theta_mem(1.0))) * H.noise(1))):
        o = out[name]
        assert len(set(o["ntr"].values())) == 1 and set(o["Q"]) == set(H.KINDS)         # одинаковое включение (AM-M16)
        for kind in H.KINDS:
            df = H.run(kind, y)
            m = df["active"].to_numpy()
            r = (y / df["F"].to_numpy())[m]
            assert o["Q"][kind] == pytest.approx(float(np.mean(r - np.log(r) - 1.0)), rel=1e-9)
            assert o["adm"][kind] == pytest.approx(float((df[df["active"]].groupby("refit_R")[["gam_c", "gam_p", "th_c0", "th_p0", "th_c1", "th_p1"]].first().abs().sum(axis=1) > 0).mean()))


def qo_ok(o, lnf, z) -> bool:
    return bool(np.isclose(o["Qo"], float(_ell0(np.exp(lnf)[ACT] * z[ACT], lnf[ACT]).mean()), rtol=1e-9))


def test_mutation_sign_of_ln_f_in_oracle_is_caught(monkeypatch):
    """Мутация «знак ln F* в Qo» (ℓ(y, −ln F*)): девятый вызов RL.ell в `one_rep` — оракульный; известный ответ ловит."""
    n, ell0, want = [0], RL.ell, H.stub().lnf0[ACT]

    def flipped(rv, lnf):      # оракульный вызов узнаём по аргументу: ln F⁰ активных дней (в обучении и в Q такого аргумента нет)
        hit = np.shape(lnf) == want.shape and np.array_equal(np.asarray(lnf, float), want)
        n[0] += hit
        return ell0(rv, -np.asarray(lnf, float) if hit else lnf)
    monkeypatch.setattr(AS.RL, "ell", flipped)
    o = AS.one_rep(("null", (0.0,) * 6, 0))
    assert n[0] == 1 and not qo_ok(o, H.stub().lnf0, H.noise(0))


def test_one_rep_oracle_q_is_qlike_of_true_f_star(reps_out):
    """Оракул: Q(F*) = mean_{активные} ℓ(Y, F*) — истинный прогноз, не ln F с обратным знаком."""
    out, _ = reps_out
    lnf0 = H.stub().lnf0
    for name, lnf, z in (("null", lnf0, H.noise(0)), ("mem", lnf0 + pi() * ln_m("AM", AS.theta_mem(1.0)), H.noise(1))):
        y = np.exp(lnf) * z
        want = float(RL.ell(y[ACT], lnf[ACT]).mean())
        assert want == pytest.approx(float(np.mean(z[ACT] - np.log(z[ACT]) - 1.0)), rel=1e-9)      # на истине Q(F*) = Q_or повтора
        assert out[name]["Qo"] == pytest.approx(want, rel=1e-9)
