"""S-T-WALK (Ж-262), тестировщик: `t_model` — вложение Н1, положительность 𝓜_T, три формы, границы, признаки, восстановление известного δ (S_T_SPEC разд. 4, 5, 11.3; mutations.md № 181)."""
import torch  # noqa: I001

import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL
from models_v2.s18 import t_model as TM
import test_s18_t_model_h as H

ZERO = {f: torch.zeros(TM.NP[f], dtype=torch.float64) for f in TM.FORMS}


def test_api_constants():
    assert TM.FORMS == ("T", "T0", "DT") and TM.NP == {"T": 2, "T0": 1, "DT": 2} and TM.SEEDS == RL.SEEDS == (0, 1, 2, 3, 4)
    assert TM.bounds("T") == [(-1.0, 1.0)] * 2 and TM.bounds("T0") == [(-1.0, 1.0)] and TM.bounds("DT") == [(-3.0, 3.0)] * 2
    assert set(TM.SRC) == {"rckt", "rcktp", "rckts", "rckt0", "rcdt"}
    assert [TM.SRC[k][0] for k in ("rckt", "rcktp", "rckts", "rckt0", "rcdt")] == ["T", "T", "T", "T0", "DT"]


@pytest.mark.parametrize("form", TM.FORMS)
def test_nest_h1_delta_zero_is_base_bitwise(form):
    """Н1 на уровне модели: δ = 0 (θ = 0 у DT) ⇒ ln C_T = ln C_R ровно: expm1(η+0) − expm1(η) = 0 точно, 0·z = 0."""
    D, lv, _ = H.syn(800, 1)
    V = RL.view(D, lv, np.arange(800))
    got = TM.lnc_of(ZERO[form], V, form)
    want = torch.log(torch.as_tensor(D.cr)) if form == "DT" else torch.log(V.c8 * V.mr)
    assert torch.equal(got, want)
    if form != "DT":     # и у 𝓜: 𝓜_T(0) = 𝓜_R точно (спец. разд. 4.3)
        assert torch.equal(V.mr + V.sl * (torch.expm1(V.ep) - torch.expm1(V.ep)), V.mr)


def test_nest_sensitive_expm1_difference_is_not_zero_for_nonzero_delta():
    """Чувствительность Н1: при δ ≠ 0 ln C_T ≠ ln C_R (иначе проверка выше ничего не проверяет)."""
    D, lv, _ = H.syn(800, 1)
    V = RL.view(D, lv, np.arange(800))
    v = torch.as_tensor(np.array([0.3, 0.0]))
    assert float((TM.lnc_of(v, V, "T") - torch.log(V.c8 * V.mr)).abs().min()) > 1e-4


@pytest.mark.parametrize("form,v", [("T", [0.3, -0.5]), ("T", [-1.0, 1.0]), ("T0", [0.7]), ("DT", [0.4, -0.6]), ("DT", [-3.0, 3.0])])
def test_forms_equal_independent_numpy_reference(form, v):
    D, lv, _ = H.syn(700, 2)
    V = RL.view(D, lv, np.arange(700))
    np.testing.assert_allclose(TM.lnc_of(torch.as_tensor(np.array(v)), V, form).numpy(), H.lnc_ref(D, form, v), rtol=0, atol=1e-12)


def test_three_forms_are_distinct_and_t0_ignores_z_dt_uses_base_c():
    D, lv, _ = H.syn(700, 3)
    V = RL.view(D, lv, np.arange(700))
    v = torch.as_tensor(np.array([0.3, 0.4]))
    t, dt = TM.lnc_of(v, V, "T"), TM.lnc_of(v, V, "DT")
    assert not torch.allclose(t, dt, atol=1e-6)
    D2 = TM.TData(**{**{k: getattr(D, k) for k in TM.FIELDS}, "zl": D.zl + 5.0})
    V2 = RL.view(D2, lv, np.arange(700))
    assert torch.equal(TM.lnc_of(v[:1], V, "T0"), TM.lnc_of(v[:1], V2, "T0"))           # T0: z не входит
    assert not torch.allclose(TM.lnc_of(v, V, "T"), TM.lnc_of(v, V2, "T"), atol=1e-6)    # T: входит
    assert torch.equal(TM.lnc_of(torch.as_tensor(np.array([0.3, 0.0])), V, "T"), TM.lnc_of(v[:1], V, "T0"))     # T при δ1 = 0 ≡ T0
    # DT — поправка к C_R (rck.C), а не к cfg8·𝓜: сдвигаем cr — DT идёт за ним, T нет
    D3 = TM.TData(**{**{k: getattr(D, k) for k in TM.FIELDS}, "cr": D.cr * 2.0})
    V3 = RL.view(D3, lv, np.arange(700))
    assert torch.allclose(TM.lnc_of(v, V3, "DT") - TM.lnc_of(v, V, "DT"), torch.full_like(t, np.log(2.0)), atol=1e-12)
    assert torch.equal(TM.lnc_of(v, V3, "T"), t)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_positivity_and_identity_of_m_t_on_bounds(seed):
    """𝓜_T > 0 при всех δ ∈ [−1; 1]² (и z ± 5) и ŝ_L = ŝ_p (граница); эквивалентная запись разд. 4.1 совпадает."""
    D, lv, D0 = H.syn(500, seed, su_sl=1.0)
    D.sl[:50] = D0.sp[:50]       # ŝ_L = ŝ_p — предельный случай
    for d0 in (-1.0, 0.0, 1.0):
        for d1 in (-1.0, 0.0, 1.0):
            for z in (-5.0, 0.0, 5.0):
                dl = d0 + d1 * z
                m = D.mr + D.sl * (np.expm1(D.ep + dl) - np.expm1(D.ep))
                assert (m > 0).all() and np.isfinite(m).all()
                V = RL.view(TM.TData(**{**{k: getattr(D, k) for k in TM.FIELDS}, "zl": np.full(500, z)}), lv, np.arange(500))
                lnc = TM.lnc_of(torch.as_tensor(np.array([d0, d1])), V, "T").numpy()
                assert np.isfinite(lnc).all()
                np.testing.assert_allclose(np.exp(lnc), D.c8 * m, rtol=1e-12)
                # тождество: ŝ_u + ŝ_c e^{η_c} + (ŝ_p − ŝ_L) e^{η_p} + ŝ_L e^{η_p+δ} — через ŝ_c·expm1(η_c) из 𝓜_R
                ec_part = D.mr - D0.sp * np.expm1(D.ep) - 1.0
                alt = 1.0 + ec_part + (D0.sp - D.sl) * np.expm1(D.ep) + D.sl * np.expm1(D.ep + dl)
                np.testing.assert_allclose(alt, m, rtol=1e-12)


def test_positivity_mutation_sl_above_sp_breaks():
    """Подложенная ошибка: ŝ_L > ŝ_p (другой знаменатель, T-M14) при сильном δ < 0 даёт 𝓜_T ≤ 0 — ограничение ŝ_L ≤ ŝ_p существенно."""
    D, lv, D0 = H.syn(500, 4)
    bad_sl = D0.sp * 40.0
    m = D.mr + bad_sl * (np.expm1(D.ep - 1.0) - np.expm1(D.ep))
    assert (m <= 0).any()


def test_features_nonfinite_sl_switches_component_off_and_zl_zero():
    d = pd.bdate_range("2020-01-01", periods=6)
    feat = pd.DataFrame(dict(sL=[0.1, np.nan, 0.0, 0.2, 0.3, np.inf], zL=[0.5, 0.7, 0.9, np.nan, -0.4, 1.0], sL_bar=[0.05] * 6), index=d)
    sl, zl = TM.features("rckt", feat, d)
    np.testing.assert_array_equal(sl, [0.1, 0.0, 0.0, 0.2, 0.3, 0.0])
    np.testing.assert_array_equal(zl, [0.5, 0.0, 0.0, 0.0, -0.4, 0.0])        # z = 0 при ŝ_L = 0 и при нефинитном z
    sl0, zl0 = TM.features("rckt0", feat, d)
    np.testing.assert_array_equal(sl0, [0.05] * 6)
    assert (zl0 == 0).all()                                                    # T0: z ≡ 0
    with pytest.raises(SystemExit):
        TM.features("rckt", feat, pd.DatetimeIndex(["1999-01-01"]))


def test_features_each_series_uses_its_own_columns():
    d = pd.bdate_range("2020-01-01", periods=3)
    feat = pd.DataFrame({c: np.full(3, i + 1.0) for i, c in enumerate(("sL", "zL", "sL_p", "zL_p", "sL_s", "zL_s", "sL_bar"))}, index=d)
    got = {v: tuple(a[0] for a in TM.features(v, feat, d)) for v in TM.SRC}
    assert got == {"rckt": (1.0, 2.0), "rcktp": (3.0, 4.0), "rckts": (5.0, 6.0), "rckt0": (7.0, 0.0), "rcdt": (1.0, 2.0)}


def test_tdata_refuses_nonfinite_input():
    D, _, _ = H.syn(100, 5)
    kw = {k: getattr(D, k).copy() for k in TM.FIELDS}
    kw["ep"][3] = np.nan
    with pytest.raises(SystemExit):
        TM.TData(**kw)


def _fit_draws(dl, c_m, lam=1e-3, form="T", n=1500, k=8, base=40):
    est = []
    for s in range(k):
        D, lv, _ = H.syn(n, base + s, dl=dl, form=form, su_sl=1.0, sig=0.15, jump=0.0)
        V = RL.view(D, lv, np.arange(n))
        c, m = c_m(V) if callable(c_m) else c_m
        est.append(TM.fit(V, form, lam, c, m)[0])
    return np.array(est)


def _r_stats(V):
    return RL.clip_stats(V.rv.numpy() / np.exp(RL.ln_f(torch.log(V.c8 * V.mr), V).numpy()), np.arange(len(V.rv)))


def test_fit_known_answer_recovers_level_shift_with_unit_scale():
    """Известный ответ без шкалы R: заложен δ0* = 0,5, δ1 = 0; m = 1, c велико ⇒ медиана δ̂0 по 8 выборкам в [0,35; 0,65], δ̂1 ≈ 0."""
    est = _fit_draws((0.5, 0.0), (1e6, 1.0))
    assert 0.35 <= np.median(est[:, 0]) <= 0.65 and abs(np.median(est[:, 1])) < 0.25


def test_fit_known_answer_recovers_slope_under_procedure_r_scale():
    """Под процедурой R (c, m по x⁰ = RV/F(0)) уровень впитывается m — это свойство R, а не ошибка; наклон по z_L (среднее 0) m не впитывает: δ1* = 0,5 восстанавливается."""
    est = _fit_draws((0.0, 0.5), _r_stats)
    assert 0.3 <= np.median(est[:, 1]) <= 0.7 and abs(np.median(est[:, 0])) < 0.2


def test_fit_zero_signal_stays_near_zero_and_seed_zero_start_is_exact_zero():
    assert np.array_equal(TM._x0("T", 0), np.zeros(2)) and np.array_equal(TM._x0("DT", 0), np.zeros(2)) and np.array_equal(TM._x0("T0", 0), np.zeros(1))
    for s in (1, 2, 3, 4):
        x = TM._x0("T", s)
        assert (np.abs(x) < 0.5).all() and not np.array_equal(x, np.zeros(2))
    D, lv, _ = H.syn(1200, 70, dl=(0.0, 0.0))
    V = RL.view(D, lv, np.arange(1200))
    c, m = RL.clip_stats(V.rv.numpy() / np.exp(RL.ln_f(torch.log(V.c8 * V.mr), V).numpy()), np.arange(1200))
    th = TM.fit(V, "T", 1e-1, c, m)[0]
    assert np.abs(th).max() < 0.3          # сильный штраф + нулевой сигнал ⇒ параметры у нуля


def test_loss_equals_r_loss_arithmetic_with_penalty():
    """loss = mean ρ_κ(ln RV − ln F − ln m) + λ‖v‖² независимо (`r_loss.rho`, `ln_f`)."""
    D, lv, _ = H.syn(600, 6)
    V = RL.view(D, lv, np.arange(600))
    v, c, m, lam = np.array([0.3, -0.4]), 1.6, 0.9, 1e-2
    lnf = RL.ln_f(torch.as_tensor(H.lnc_ref(D, "T", v)), V).numpy()
    w, k = np.log(V.rv.numpy()) - lnf - np.log(m), c / m
    r = np.where(w <= np.log(k), np.exp(w) - w - 1.0, (k - 1 - np.log(k)) + (k - 1) * (w - np.log(k)))
    want = float(r.mean()) + lam * float((v ** 2).sum())
    assert (w > np.log(k)).sum() >= 10
    assert abs(float(TM.loss(torch.as_tensor(v), V, "T", lam, c, m)) - want) < 1e-12
    assert abs(float(TM.loss(torch.as_tensor(v), V, "T", 0.0, c, m)) - (want - lam * float((v ** 2).sum()))) < 1e-12


def test_frozen_parts_equal_per_row_forward_of_released_theta():
    """𝓜_R, η_p каждой пары — из θ_R **её собственной** строки (выпущенный θ_R(d_j), класс № 179), не текущего месяца."""
    n = 300
    D0, _ = H.SY.synth_data(n, 8, np.zeros(6))
    th = np.zeros((n, 6))
    th[100:200] = H.THETA_R
    th[200:] = H.THETA_R * np.array([0.5, 1.2, -1.0, 2.0, 0.3, -0.7])
    rck = pd.DataFrame(th, columns=list(CM.NAMES["CK"]))
    mr, ep = TM.frozen_parts(pd.DataFrame(dict(d=np.arange(n))), rck, D0)
    for j in (0, 50, 99, 100, 150, 199, 200, 299):
        V = D0.view(np.array([j]))
        v = torch.as_tensor(th[j])
        assert mr[j] == CM.forward(v, V, "CK")["M"].numpy()[0]
        assert abs(ep[j] - float(v[1] * V.xp[0] + v[3] + v[5] * V.zp[0])) < 1e-15
    assert (mr[:100] == 1.0).all() and (ep[:100] == D0.view(np.arange(100)).xp.numpy() * 0).all()      # θ_R = 0 ⇒ 𝓜_R = 1, η_p = 0


def test_predict_lnc_is_mean_of_thetas():
    D, lv, _ = H.syn(300, 9)
    V = RL.view(D, lv, np.arange(300))
    a, b = np.array([0.2, 0.1]), np.array([-0.4, 0.5])
    got = TM.predict_lnc([a, b], V, "T")
    np.testing.assert_allclose(got, 0.5 * (H.lnc_ref(D, "T", a) + H.lnc_ref(D, "T", b)), atol=1e-12)
