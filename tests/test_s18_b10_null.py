"""S-B10-IMPL-3 (Ж-260; `S_B10_SPEC.md`, разд. 6.5, 10.4), тестировщик: нулевая синтетика `b10_null`. Известные ответы: мир RV_syn = W5-G·Z (не S-RCK), D_M цел (2198, sha d / t⁺ разд. 9),
ноль синтетики = слои над cfg8 при b = 0 и RV_syn (состояние пересчитано, не от реальной RV), seeds 0…9 различны, чтение боевых данных без записи (№ 145). Метрики `parts_stats` — на ручном примере; `summary` / `abs_bounds` / `rule_abs`. Мутации — `test_s18_b10_null_mut`."""
import torch  # noqa: F401  (первым, класс № 152)

import hashlib

import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import b10_layers as BL
from models_v2.s18 import b10_null as N
from models_v2.s18 import b10_walk as BW
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as W
from models_v2.s18 import z_walk_syn as SYN

SHA = dict(d="e2cf130efaa4c1d9", t_plus="cb083675964ec376")
W5G_F = lambda: pd.read_parquet(RL.W5G, columns=["F"])["F"].to_numpy(float)


@pytest.fixture(scope="module")
def cx():
    return BW.ctx()


def sha16(s) -> str:     # как гейт разд. 9: сырые байты колонки
    return hashlib.sha256(np.ascontiguousarray(s.to_numpy()).tobytes()).hexdigest()[:16]


def world_problems(cx, synth=N.synth_ctx, zero=N.zero_series, f0=N.f0_of, seed=3) -> list:
    """Детектор мира синтетики (мутации разд. 10.4): RV ≠ реальной, RV_syn/Z = W5-G побитно, D_M цел, ноль над RV_syn и состояние пересчитано."""
    cs, bad = synth(cx, seed), []
    rv = cs.x["rv"].to_numpy(float)
    bad += ["D_M сокращён: %d дат" % len(cs.x)] * (len(cs.x) != 2198 or len(cs.D.rv) != 2198)
    bad += ["синтетическая RV = реальной"] * (len(rv) == len(cx.x) and np.array_equal(rv, cx.x["rv"].to_numpy(float)))
    bad += ["x.rv ≠ D.rv"] * (not np.array_equal(rv, np.asarray(cs.D.rv, float)))
    if len(rv) == 2198:
        bad += ["F⁰ синтетики ≠ W5-G"] * (not np.allclose(rv / SYN.noise(2198, seed), W5G_F(), rtol=1e-14, atol=0))
        z = zero(cs)
        bad += ["ноль: RV не синтетическая (слои над реальной RV)"] * (not np.array_equal(z["rv"].to_numpy(float), rv))
        bad += ["ноль синтетики = W5-G реальной RV (β, π над реальной RV)"] * np.array_equal(z["F"].to_numpy(float), W5G_F())
        bad += ["ноль ≠ слои над cfg8 при b = 0 и RV_syn"] * (not np.array_equal(z["F"].to_numpy(float), BL.layers(cs.x, cs.x["C"].to_numpy(float), cs.gap, np.zeros(2))["F"].to_numpy(float)))
        bad += ["состояние нуля не пересчитано (π^base реальной RV)"] * np.allclose(z["pi_base"].to_numpy(float), cx.x["pi"].to_numpy(float), rtol=0, atol=1e-12)
    return bad


def test_honest_world_is_clean(cx):
    assert world_problems(cx) == []


def test_f0_is_w5g_not_rck_and_they_differ(cx):     # предпосылка мутации «F⁰ = S-RCK»: ряды различаются
    rck = pd.read_parquet(W.R_DIR / "rck.parquet", columns=["F"])["F"].to_numpy(float)
    assert np.array_equal(N.f0_of(cx), W5G_F()) and not np.allclose(rck, W5G_F(), rtol=1e-12, atol=0)


def test_world_is_w5g_times_noise_known_answer_and_seeds_differ(cx):
    f0 = W5G_F()
    for s in (0, 1, 9):
        assert np.array_equal(N.synth_ctx(cx, s).x["rv"].to_numpy(float), f0 * SYN.noise(2198, s))
    rvs = {N.synth_ctx(cx, s).x["rv"].to_numpy(float).tobytes() for s in N.SEEDS}
    assert N.SEEDS == tuple(range(10)) and len(rvs) == 10


def test_dm_intact_in_synthetic_world(cx):
    cs = N.synth_ctx(cx, 0)
    assert len(cs.x) == 2198 and sha16(cs.x["d"]) == SHA["d"] and sha16(cs.x["t_plus"]) == SHA["t_plus"]


def test_zero_series_recomputes_state_over_synthetic_rv(cx):
    cs = N.synth_ctx(cx, 0)
    z = N.zero_series(cs)
    assert not np.allclose(z["pi_base"].to_numpy(float), cx.x["pi"].to_numpy(float), rtol=0, atol=1e-6)     # доверие считалось по RV_syn
    assert np.array_equal(z["C"].to_numpy(float), cs.x["C"].to_numpy(float)) and np.array_equal(z["pi"].to_numpy(float), z["pi_base"].to_numpy(float))     # b = 0: ветка побитно


def test_real_ctx_is_not_modified_by_synth(cx):
    before = cx.x["rv"].to_numpy(float).copy()
    N.synth_ctx(cx, 4)
    assert np.array_equal(cx.x["rv"].to_numpy(float), before) and np.array_equal(np.asarray(cx.D.rv, float), before)


def frames(P, K):
    """Ручной пример: l8 = 0, π_z = 0,4, π = 0,6 ⇒ ln C = 2K, ln M = K − 5P (тогда P_t, K_t разд. 6.1 равны заданным)."""
    P, K, n = np.asarray(P, float), np.asarray(K, float), len(P)
    x = pd.DataFrame(dict(rv=np.full(n, 1.3), C=np.ones(n), M=np.exp(K - 5 * P)))
    cs = type("CS", (), {"x": x})()
    df = pd.DataFrame(dict(active=np.ones(n, bool), F=np.full(n, 1.3), C=np.exp(2 * K), pi=np.full(n, 0.6)))
    z = pd.DataFrame(dict(F=np.full(n, 1.0), pi=np.full(n, 0.4)))
    return cs, df, z


def test_parts_stats_cancelling_parts_known_answer():
    a = np.array([0.1, -0.2, 0.3, -0.05])
    cs, df, z = frames(-a, a)     # P = −K
    parts = [(0, 4, dict(active=True, lam=0.1))]
    r = N.parts_stats(cs, df, z, parts)
    assert r["r_c"] == pytest.approx(1.0, abs=1e-12) and r["rho_pk"] == pytest.approx(-1.0, abs=1e-12) and r["share_nonzero"] == 1.0 and r["n_active"] == 4
    x0 = 1.3     # QLIKE: rv = F ⇒ ноль потери у процедуры; у нуля F = 1
    q0, q1 = x0 - np.log(x0) - 1.0, 0.0
    assert r["qlike_rel_pct"] == pytest.approx(100 * (q1 / q0 - 1.0), abs=1e-9)


def test_parts_stats_r_c_uses_absolute_values_not_signed_sums_and_skips_inactive():
    P, K = np.array([1.0, -1.0, 0.3, 5.0]), np.array([1.0, -1.0, 0.2, -7.0])     # P = K на первых двух: |P + K| не гасит, суммы со знаком гасят
    cs, df, z = frames(P, K)
    df["active"] = [True, True, True, False]     # четвёртая дата неактивна: в меры не входит
    r = N.parts_stats(cs, df, z, [(0, 3, dict(active=True, lam=0.0)), (3, 4, dict(active=False, lam=0.0))])
    s = np.abs(P + K)[:3].sum() / (np.abs(P) + np.abs(K))[:3].sum()
    assert r["r_c"] == pytest.approx(1 - s, abs=1e-12) and r["r_c"] < 0.1 and r["n_active"] == 3 and r["share_nonzero"] == 0.0
    assert r["rho_pk"] == pytest.approx(np.corrcoef(P[:3], K[:3])[0, 1], abs=1e-12)


def rows_of(vals):
    return pd.DataFrame([dict(kind="seed", seed=i, var="b10", qlike_rel_pct=v, share_nonzero=0.5, rho_pk=v / 10, r_c=abs(v)) for i, v in enumerate(vals)])


def test_summary_known_answer_and_ignores_nan():
    v = [1.0, 2.0, 3.0, 4.0, 5.0]
    s = N.summary(rows_of(v))
    g = lambda var, it, st: float(s[(s["var"] == var) & (s["item"] == it) & (s["stat"] == st)]["value"].iloc[0])
    assert g("b10", "qlike_rel_pct", "mean") == 3.0 and g("b10", "qlike_rel_pct", "std") == pytest.approx(np.std(v, ddof=1)) and g("b10", "qlike_rel_pct", "q05") == pytest.approx(1.2)
    assert g("b10", "qlike_rel_pct", "q95") == pytest.approx(4.8) and np.isnan(g("b10p", "qlike_rel_pct", "mean"))     # нет строк b10p


def test_abs_bounds_use_modulus_and_rule_abs_boundaries():
    lo, hi = N.abs_bounds(rows_of([-3.0, 1.0, -2.0, 0.5, 4.0]))
    a = np.array([3.0, 1.0, 2.0, 0.5, 4.0])
    assert (lo, hi) == (pytest.approx(np.percentile(a, 5)), pytest.approx(np.percentile(a, 95)))
    assert N.rule_abs(-lo, lo, hi) == N.rule_abs(lo, lo, hi) == "не отличим от шума процедуры"     # знак не важен
    assert N.rule_abs(hi * 1.01, lo, hi) == N.rule_abs(-hi * 1.01, lo, hi) == "вне 5–95 % распределения модуля Δ_null"
    assert N.rule_abs(lo * 0.5, lo, hi) == "вне 5–95 % распределения модуля Δ_null"


def test_texts_round_trip_and_header(tmp_path):
    rows = rows_of([0.1, -0.2, 0.3])
    p = tmp_path / "S_B10_NULL.csv"
    p.write_text(N.texts(rows), encoding="utf-8")
    s, m = N.read(p)
    assert N.texts(rows).startswith("# исследовательский результат на раскрытой истории, не OOS") and len(s) == 3 and len(m) == len(N.summary(rows))
    assert np.allclose(s["qlike_rel_pct"], [0.1, -0.2, 0.3])


def test_run_refuses_before_compute_when_registry_not_ready(monkeypatch):     # № 30
    ev = []
    monkeypatch.setattr(N.REG, "require", lambda i: ev.append(i) or (_ for _ in ()).throw(SystemExit("нет в реестре")))
    monkeypatch.setattr(N.BW, "ctx", lambda: (_ for _ in ()).throw(AssertionError("счёт до реестра")))
    with pytest.raises(SystemExit, match="нет в реестре"):
        N.run()
    assert ev == [N.REG.IDS[0]]


def test_real_null_csv_check_ok_and_read_only_when_present():     # № 123: только при готовом S_B10_NULL.csv
    if not N.OUT.exists():
        pytest.skip("S_B10_NULL.csv ещё не посчитан")
    h = hashlib.sha256(N.OUT.read_bytes()).hexdigest()
    assert N.check() == [] and hashlib.sha256(N.OUT.read_bytes()).hexdigest() == h
