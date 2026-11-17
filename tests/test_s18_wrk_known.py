"""W12-RK, известные ответы по модели (`wrk_model`) и генератору (`wrk_syn`): независимое совместное гауссовское распределение против фильтра, Σ положительно определена и равна формуле,
Σ ≡ const (abl), прогноз против квадратуры Гаусса — Эрмита, k_T, градиент, правило выбора старта, идентификация (a₁ = 0, b₁ = 1), масштабная инвариантность признаков Σ,
φ дня t⁺ (`phi_of`), кадр (`frame`), оракул без Y. Seeds 82500…82540 (`test_s18_wrk_ver.py`)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import test_s18_wrk_ver as V
from models_v2.s18 import wk_data as WKD
from models_v2.s18 import wrk_model as KM
from models_v2.s18 import wrk_syn as KS
from models_v2.s18 import wrk_walk as WW

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")      # ложные RuntimeWarning matmul (Accelerate, macOS) в боевом sig_arrays


def rand_case(seed: int, k: int, n: int = 36, brk_at: int = 14, well: bool = False):
    """well = True: уровни l ∈ [−2; 0,5], наклоны ±0,2 — совместная ковариация `joint` хорошо обусловлена (иначе ошибка независимой формулы ~1e-4, не фильтра)."""
    rng = np.random.default_rng(seed)
    th = np.array([rng.uniform(lo, hi) for lo, hi in KM.B_ECON[k]])
    th[3 if k == 2 else 2] = max(th[3 if k == 2 else 2], np.log(0.01))      # q ≥ 0,01: при q → 0 совместная ковариация вырождена
    if well:
        th[1] = np.clip(th[1], -0.7, 0.7)
        if k == 2:
            th[2] = np.clip(th[2], -0.3, 0.3)      # α + γ внутри единичного круга: иначе дисперсия u растёт геометрически и `joint` теряет точность
        th[3 if k == 2 else 2] = max(th[3 if k == 2 else 2], np.log(0.05))
        lo_ = 6 if k == 2 else 3
        th[lo_: 9 if k == 2 else 4] = np.clip(th[lo_: 9 if k == 2 else 4], -2.0, 0.5)
    e = KM.unpack_econ(th, k)
    psi = KM.psi_const(e, k)
    psi[len(e["l"]):] = rng.uniform(-0.2 if well else -0.5, 0.2 if well else 0.5, len(psi) - len(e["l"]))
    f = rng.normal(-3, 0.3, n)
    y1 = f + rng.normal(0, 0.6, n)
    y2 = 0.2 + 0.96 * y1 + rng.normal(0, 0.5, n)
    brk = np.zeros(n, bool)
    brk[[0, brk_at]] = True
    D = dict(f=f, y1=y1, y2=y2, brk=brk, phit=np.clip(rng.normal(0, 1, (n, 2)), -4, 4))
    return th, e, psi, D


@pytest.mark.parametrize("k", [2, 1])
@pytest.mark.parametrize("j", range(4))
def test_filter_equals_independent_joint_gaussian(k, j):
    """m⁻, P⁻ и NLL мер — совместное гауссовское распределение (без рекурсии), включая разрыв цепочки (строка 14)."""
    th, e, psi, D = rand_case(82530 + 10 * k + j, k)
    n, nlik = len(D["f"]), 30
    nll, (mp, Pp, _, _) = KM._run(D, n, e, psi, k, nlik)
    Sg = V.my_sigma(psi, D["phit"], k)
    mj, Pj, nj = V.joint(k, D["f"], D["y1"], D["y2"], D["brk"], V.my_econ(th, k), Sg, nlik)
    assert np.allclose(mp, mj, rtol=1e-7, atol=1e-8) and np.allclose(Pp, Pj, rtol=1e-7, atol=1e-10), "m⁻ / P⁻ ≠ совместному гауссовскому распределению"
    assert abs(nll - nj) <= 1e-9 * abs(nj), "NLL фильтра ≠ плотности совместного распределения: %r %r" % (nll, nj)
    mm, PP = V.my_filter(k, D["f"], D["y1"], D["y2"], D["brk"], V.my_econ(th, k), Sg)
    assert np.allclose(mp, mm, rtol=1e-12) and np.allclose(Pp, PP, rtol=1e-12)


def test_break_resets_prior_to_c_q():
    th, e, psi, D = rand_case(82535, 2)
    _, (mp, Pp, _, _) = KM._run(D, 36, e, psi, 2, 0)
    for i in (0, 14):
        assert mp[i] == e["c"] and Pp[i] == e["q"], "после разрыва априор не N(c, q) (строка %d)" % i
    assert Pp[15] != e["q"] or e["al"] == 0.0, "после разрыва цепочка не продолжается"


@pytest.mark.parametrize("k", [2, 1])
def test_sigma_positive_definite_and_equals_formula(k):
    """Σ_i = L Lᵀ положительно определена при любых ψ, φ̃ (диагональ — экспонента) и равна независимой формуле."""
    rng = np.random.default_rng(82536 + k)
    n = 400
    ph = np.clip(rng.normal(0, 2.5, (n, 2)), -4, 4)
    for _ in range(40):
        psi = np.r_[rng.uniform(-3, 1, 3), rng.uniform(-1, 1, 6)] if k == 2 else np.r_[rng.uniform(-3, 1), rng.uniform(-1, 1, 2)]
        L11, L21, L22 = KM.sig_arrays(psi, ph, k)
        s = V.my_sigma(psi, ph, k)
        got = (L11 ** 2, L11 * L21, L21 ** 2 + L22 ** 2)
        for g, r in zip(got, s):
            assert np.allclose(g, r, rtol=1e-12, atol=0.0), "Σ_i ≠ независимой формуле"
        assert (L11 > 0).all(), "диагональ Холецкого не положительна (не экспонента)"
        if k == 2:
            assert (L22 > 0).all()
            for i in range(0, n, 20):      # положительная определённость: разложение Холецкого существует (иначе LinAlgError)
                np.linalg.cholesky(np.array([[got[0][i], got[1][i]], [got[1][i], got[2][i]]]))


def test_sigma_constant_equals_abl():
    """w = 0 ⇒ Σ_i одинакова по всем строкам и не зависит от φ̃; psi_const(econ) = (l, 0)."""
    th, e, _, D = rand_case(82537, 2)
    psi = KM.psi_const(e, 2)
    assert (psi[3:] == 0).all() and np.array_equal(psi[:3], e["l"])
    L = KM.sig_arrays(psi, D["phit"], 2)
    L2 = KM.sig_arrays(psi, D["phit"] * 3.7 + 1.0, 2)
    for a, b in zip(L, L2):
        assert (a == a[0]).all() and np.array_equal(a, b), "постоянная Σ зависит от φ̃"
    assert np.isclose(L[0][0], np.exp(e["l"][0])) and np.isclose(L[1][0], e["l"][1]) and np.isclose(L[2][0], np.exp(e["l"][2]))


@pytest.mark.parametrize("k", [2, 1])
def test_forecast_gauss_part_equals_gauss_hermite_and_point_is_diag(k):
    """F-часть: exp(h − f) = E exp(u), u ~ N(m⁻, P⁻) — квадратура Гаусса — Эрмита по m⁻, P⁻ независимого совместного распределения; точечная версия (diag) — ровно f + m⁻."""
    th, e, psi, D = rand_case(82538 + k, k)
    n = 36
    fc = KM.forecast(D, n, e, psi, k)
    fp = KM.forecast(D, n, e, psi, k, point=True)
    mj, Pj = V.my_filter(k, D["f"], D["y1"], D["y2"], D["brk"], V.my_econ(th, k), V.my_sigma(psi, D["phit"], k))      # сам my_filter сверен с joint в test_filter_equals_independent_joint_gaussian
    x, w = np.polynomial.hermite.hermgauss(80)
    for i in range(n):
        ge = float(np.sum(w * np.exp(mj[i] + np.sqrt(2 * Pj[i]) * x)) / np.sqrt(np.pi))
        assert abs(np.exp(fc["h"][i] - D["f"][i]) / ge - 1) <= 1e-7, "гауссова часть прогноза ≠ квадратуре (строка %d)" % i
        assert abs(fp["h"][i] - (D["f"][i] + mj[i])) <= 1e-7, "diag ≠ f + m⁻"
    assert (fc["h"] > fp["h"]).all(), "½P⁻ не добавлена: h основного ≤ h diag"


def test_k_T_is_qlike_optimal_constant():
    rng = np.random.default_rng(82541)
    h = rng.normal(-3, 0.3, 500)
    Y = np.exp(h + 0.07 + rng.normal(0, 0.4, 500))
    kT = KM.k_T(h, Y)
    ql = lambda k_: float(np.mean(Y * np.exp(-(h + k_)) + (h + k_)))  # noqa: E731  QLIKE без слагаемых, не зависящих от k
    assert abs(float(np.mean(1.0 - Y * np.exp(-(h + kT))))) <= 1e-12, "производная QLIKE в k_T ≠ 0"
    assert ql(kT) < ql(kT + 0.01) and ql(kT) < ql(kT - 0.01)
    assert abs(KM.k_T(np.zeros(5), np.full(5, np.e ** 0.3)) - 0.3) <= 1e-15, "известный ответ: Y = e^{h + 0,3}"


def test_nll_sig_has_penalty_and_nll_econ_is_mean_nll():
    th, e, psi, D = rand_case(82542, 2)
    nP = 30
    nll_pen = KM.nll_sig(psi, D, nP, e, 2)
    base = KM._run(D, nP, e, psi, 2, nP)[0] / nP
    w = psi[3:]
    assert KM.LAM_W == 1e-3
    assert abs(nll_pen - base - 1e-3 * float(w @ w)) <= 1e-13, "штраф λ_w‖w‖² не равен 10⁻³‖w‖²"
    mj, Pj, nj = V.joint(2, D["f"], D["y1"], D["y2"], D["brk"], V.my_econ(th, 2), V.my_sigma(KM.psi_const(e, 2), D["phit"], 2), nP)
    assert abs(KM.nll_econ(th, D, nP, 2) - nj / nP) <= 1e-9 * abs(nj / nP), "nll_econ ≠ средней NLL мер пула"


def test_grad_cd_known_function_and_nll():
    g = KM.grad_cd(lambda x: float(np.sum(x ** 3) + x[0] * x[1]), np.array([0.5, -1.0, 2.0]))
    assert np.allclose(g, [3 * 0.25 - 1.0, 3 * 1.0 + 0.5, 12.0], rtol=1e-8), "центральная разность ≠ аналитическому градиенту"
    th, e, psi, D = rand_case(82543, 2)
    fun = lambda t: KM.nll_econ(t, D, 30, 2)  # noqa: E731
    g1, h = KM.grad_cd(fun, th), 1e-5
    g2 = np.array([(fun(th + h * np.eye(9)[j]) - fun(th - h * np.eye(9)[j])) / (2 * h) for j in range(9)])
    assert np.allclose(g1, g2, rtol=1e-5, atol=1e-8), "градиент nll_econ ≠ независимой разности"


def test_best_picks_minimum_and_tiebreak():
    fun = lambda x: float(3.0 * (x[0] ** 2 - 1.0) ** 2 + 0.3 * x[0])  # noqa: E731  два минимума: ≈ −1,01 (ниже) и ≈ +0,99; высокий барьер между ними
    b = [(-3.0, 3.0)]
    x, v, j, vals, ok = KM._best(fun, [[1.05], [-1.05]], b)
    assert vals[1] < vals[0] - 0.3 and j == 1 and x[0] < 0 and v == min(vals), "выбран не минимум цели среди стартов: %s" % vals
    fun2 = lambda x: float((x[0] - 1.0) ** 2)  # noqa: E731  оба старта — в один минимум: ничья ≤ 1e-12 → меньший номер
    _, _, j2, vals2, _ = KM._best(fun2, [[3.0], [-2.0], [0.2]], b)
    assert j2 == 0 and max(vals2) - min(vals2) < 1e-12


def test_fit_econ_sig_not_worse_than_abl_point_and_identification():
    Ds = V.world("pos", V.S["pos"])
    a, b = V.act_months()[0]
    from models_v2.s18 import r_loss as RL
    P = RL.pool_of("CK", None, Ds["x"], a)
    assert np.array_equal(P, np.arange(len(P)))
    Dm = dict(f=Ds["f"][:b], y1=Ds["y1"][:b], y2=Ds["y2"][:b], brk=Ds["brk"][:b], phit=KM.std_phi(Ds["phi"][:b], P))
    nP = len(P)
    e = KM.fit_econ(Dm, nP, 2)
    assert e["nll"] == min(e["vals"]) and e["nll"] <= KM.nll_econ(np.array(KM.starts_econ(Dm, nP, 2)[0]), Dm, nP, 2) + 1e-12
    s = KM.fit_sig(Dm, nP, e, 2)
    assert s["obj"] <= s["obj0"] + 1e-12 and s["obj"] == min(s["vals"]), "цель Σ-подгонки выше цели в точке abl или не минимум по стартам"
    assert len(e["th"]) == 9 and set(KM.unpack_econ(e["th"], 2)) == {"c", "al", "ga", "q", "a2", "b2", "l"}, "основа: не 9 чисел или есть a1 / b1"
    e1 = KM.unpack_econ(np.array([0.1, 0.5, -2.0, -1.0]), 1)
    assert (e1["ga"], e1["a2"], e1["b2"]) == (0.0, 0.0, 1.0), "k = 1: γ ≡ 0, a₂ = 0, b₂ = 1"
    assert KM.B_ECON[2][5] == (0.2, 2.0) and KM.B_ECON[2][1] == (-0.95, 0.99) and KM.B_ECON[2][2] == (-1.5, 1.5) and KM.W_BOUND == (-1.0, 1.0)


def test_std_phi_known_answer_and_affine_invariance():
    rng = np.random.default_rng(82544)
    ph = rng.normal(5, 2, (100, 2))
    T = np.arange(60)
    got = KM.std_phi(ph, T)
    mu, sd = ph[:60].mean(0), ph[:60].std(0, ddof=1)
    assert np.array_equal(got, np.clip((ph - mu) / sd, -4, 4)) and abs(got[:60].std(0, ddof=1) - 1).max() < 0.2
    assert np.allclose(KM.std_phi(ph * 3.0 + 7.0, T), got, atol=1e-12), "φ̃ несёт уровень / масштаб φ (не инвариантна к аффинному преобразованию)"
    ph2 = ph.copy()
    ph2[60:] += 100.0
    assert np.array_equal(KM.std_phi(ph2, T)[:60], got[:60]), "статистики стандартизации зависят от строк вне пула"
    assert np.abs(KM.std_phi(ph2, T)).max() <= 4.0


def test_z2_feature_is_scale_invariant_and_responds_to_shape():
    """z2 склада K — концентрация против профиля: не зависит от масштаба доходностей (не несёт уровня RV), но реагирует на форму дня."""
    rng = np.random.default_rng(82545)
    y = rng.gamma(2.0, 1.0, (40, 53))
    pr, m = np.ones((40, 53), bool), rng.gamma(2.0, 1.0, (40, 53))
    K = m.sum(1)
    z2, _ = WKD.features(y, pr, m, K)
    z2s, _ = WKD.features(y * 7.3, pr, m * 7.3, K * 7.3)
    assert np.allclose(z2, z2s, atol=1e-12), "z2 зависит от масштаба"
    y2 = y.copy()
    y2[:, 0] *= 30
    assert (WKD.features(y2, pr, m, K)[0] > z2).all(), "z2 не растёт при концентрации дисперсии в одном баре"


def test_phi_of_known_answer_and_no_future():
    dates = pd.bdate_range("2020-01-01", periods=40)
    z2 = np.arange(40, dtype=float) ** 1.5
    tp = dates[[6, 10, 29]].to_numpy("datetime64[ns]")
    phi = WW.phi_of(dates, z2, tp)
    for r, p in zip(phi, (6, 10, 29)):
        assert r[0] == z2[p] and abs(r[1] - z2[p - 4: p + 1].mean()) <= 1e-12, "φ ≠ (z2 дня t⁺, среднее z2 за 5 сессий, оканчивающихся t⁺)"
    z2b = z2.copy()
    z2b[11:] += 50.0
    assert np.array_equal(WW.phi_of(dates, z2b, tp[:2]), phi[:2]), "φ дня t⁺ зависит от сессий после t⁺"
    for bad in (dates[[2]].to_numpy("datetime64[ns]"), np.array(["1999-01-01"], "datetime64[ns]")):
        V.expect_refuse(lambda: WW.phi_of(dates, z2, bad), "нет сессии t⁺ или 4 предыдущих")
    z2n = z2.copy()
    z2n[8] = np.nan
    V.expect_refuse(lambda: WW.phi_of(dates, z2n, tp), "NaN в φ без подстановки")


def _pairs(n=2198, shift=0):
    d = pd.bdate_range("2014-06-02", periods=n + 1)
    return pd.DataFrame({"d": d[:n], "t_plus": d[1:n + 1]})


def test_frame_refusals_and_break_flag():
    x = _pairs()
    x.loc[1000:, "d"] = x.loc[1000:, "d"] + pd.Timedelta(days=0)
    x2 = x.copy()
    x2.loc[500:, ["d", "t_plus"]] = (x2.loc[500:, ["d", "t_plus"]] + pd.Timedelta(days=3)).to_numpy()
    FA = np.full(len(x), 0.0004)
    D = WW.frame(x2, FA, None, None, None)
    assert np.flatnonzero(D["brk"]).tolist() == [0, 500] and np.allclose(D["f"], np.log(FA)), "разрыв цепочки: d_i ≠ t⁺_{i−1}"
    V.expect_refuse(lambda: WW.frame(x.iloc[:-1], FA[:-1], None, None, None), "не 2198 пар")
    xb = x.copy()
    xb.loc[7, "t_plus"] = xb.loc[7, "d"]
    V.expect_refuse(lambda: WW.frame(xb, FA, None, None, None), "d ≥ t⁺")
    FA0 = FA.copy()
    FA0[3] = 0.0
    V.expect_refuse(lambda: WW.frame(x, FA0, None, None, None), "F_A ≤ 0")
    rv, y2, ph = np.full(len(x), 4e-4), np.full(len(x), -7.8), np.zeros((len(x), 2))
    V.expect_refuse(lambda: WW.frame(x, FA, y2.copy() * np.r_[np.nan, np.ones(len(x) - 1)], ph, rv), "NaN в мере")
    rv0 = rv.copy()
    rv0[5] = 0.0
    V.expect_refuse(lambda: WW.frame(x, FA, y2, ph, rv0), "RV ≤ 0")


@pytest.mark.parametrize("k", [2, 1])
def test_gains_known_answer(k):
    th, e, psi, D = rand_case(82546 + k, k)
    n = 36
    g1, gc = KM.gains(D, n, e, psi, k)
    me = V.my_econ(th, k)
    mp, Pp = V.my_filter(k, D["f"], D["y1"], D["y2"], D["brk"], me, V.my_sigma(psi, D["phit"], k))
    Sg = V.my_sigma(psi, D["phit"], k)
    H = np.array([1.0, me["b2"]])[:k]
    for i in range(n):
        R = np.array([[Sg[0][i], Sg[1][i]], [Sg[1][i], Sg[2][i]]])[:k, :k]
        gain = np.linalg.solve(Pp[i] * np.outer(H, H) + R, H * Pp[i])
        assert abs(g1[i] - gain[0]) <= 1e-10 and abs(gc[i] - float(H @ gain)) <= 1e-10, "gains ≠ независимой формуле (строка %d)" % i


# ---------- генератор и оракул ----------

def test_null_world_target_law_and_simple_const_sigma():
    Ds = V.world("null", V.S["null"])
    r = np.log(Ds["rv"] / Ds["FA"])
    assert abs(r.mean() + 0.125) < 0.04 and abs(r.var() - 0.25) < 0.04, "нулевой мир: ln(Y/F_A) не N(−0,125; 0,25): %.3f %.3f" % (r.mean(), r.var())
    assert abs(np.log(np.mean(Ds["rv"] / Ds["FA"]))) < 0.05, "E[Y|I] ≠ F_A в нулевом мире"
    for name in ("null", "simple"):
        L = V.world(name, V.S["simple"])["true"]["L"] if name == "simple" else Ds["true"]["L"]
        assert all((a == a[0]).all() for a in L), "%s: Σ генератора не постоянна" % name
    L = V.world("pos", V.S["pos"])["true"]["L"]
    assert not (L[0] == L[0][0]).all(), "pos: Σ генератора постоянна"
    ph = V.world("pos", V.S["pos"])["phi"]
    assert abs(ph[:, 0].mean()) < 0.15 and abs(ph[:, 0].std() - 1) < 0.1


def test_generator_sequential_u_depends_only_on_past():
    """u_i — функция u_{i−1}, s_{i−1}, η_i: подмена y1 строк ≥ j (при тех же шумах) не меняет u строк ≤ j в генераторе — проверяем через прямое восстановление u из мер."""
    Ds = V.world("pos", V.S["pos"])
    w, u, f, y1 = Ds["true"]["w"], Ds["true"]["u"], Ds["f"], Ds["y1"]
    ok = ~Ds["brk"]
    ok[0] = False
    i = np.flatnonzero(ok)
    s = y1[i - 1] - f[i - 1]
    resid = u[i] - (w["c"] + w["al"] * u[i - 1] + w["ga"] * s)
    assert abs(resid.std() - np.sqrt(w["q"])) < 0.01 and abs(resid.mean()) < 0.02, "переход генератора ≠ u' = c + αu + γs + η"
    assert abs(np.corrcoef(resid[:-1], resid[1:])[0, 1]) < 0.1


def test_oracle_uses_no_target_and_no_future():
    """O на строках ≤ j не зависит от мер строк > j и от RV; оракул не читает Y (rv заменён NaN)."""
    Ds = V.world("pos", V.S["oracle"])
    O, Oc = KS.oracle(Ds), KS.oracle(Ds, True)
    j = 1500
    C = dict(Ds, y1=Ds["y1"].copy(), y2=Ds["y2"].copy(), rv=np.full(len(Ds["rv"]), np.nan))
    rng = np.random.default_rng(82547)
    C["y1"][j:] += rng.normal(0, 2, len(C["y1"]) - j)
    C["y2"][j:] += rng.normal(0, 2, len(C["y2"]) - j)
    O2 = KS.oracle(C)
    assert np.array_equal(O2[: j + 1], O[: j + 1]) and np.isfinite(O).all() and (O > 0).all() and (Oc > 0).all(), "оракул видит меры будущего или Y"
    assert not np.array_equal(O, Oc) and abs(np.mean(np.log(O / Oc))) < 0.2
