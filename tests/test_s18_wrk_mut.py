"""W12-RK, мутанты модели (`wrk_model`), прохода (`wrk_walk`) и генератора (`wrk_syn`): копии исходников в tmp_path с заменой (якорь не найден — RuntimeError, не «поймано»).
`a_*` — проверки, падающие AssertionError / SystemExit; каждая мутация привязана к проверке, которая должна упасть по её причине (подстрока сообщения). Контроль стенда — неизменённая копия проходит все `a_*`.
Боевые файлы `models_v2/s18/wrk_*.py`, `data/regen/harj_struct/W12/` не трогаются. Seeds 82500, 82501, 82540 (`test_s18_wrk_ver.py`)."""
from __future__ import annotations

import numpy as np
import pytest

import test_s18_wrk_known as T
import test_s18_wrk_ver as V
from models_v2.s18 import wrk_model as KM
from models_v2.s18 import wrk_walk as WW

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


# ---------- проверки модели: km — модуль (честный или мутантная копия `wrk_model`) ----------

def a_filter(km):
    for k in (2, 1):
        for j in range(2):
            th, e, psi, D = T.rand_case(82550 + 10 * k + j, k, well=True)
            nll, (mp, Pp, _, _) = km._run(D, 36, e, psi, k, 30)
            mj, Pj, nj = V.joint(k, D["f"], D["y1"], D["y2"], D["brk"], V.my_econ(th, k), V.my_sigma(psi, D["phit"], k), 30)
            mm, PP = V.my_filter(k, D["f"], D["y1"], D["y2"], D["brk"], V.my_econ(th, k), V.my_sigma(psi, D["phit"], k))
            assert np.allclose(mp, mm, rtol=1e-9, atol=1e-10) and np.allclose(Pp, PP, rtol=1e-9, atol=1e-10), "фильтр: m⁻ / P⁻ ≠ матричному фильтру"
            assert np.allclose(mp, mj, rtol=1e-6, atol=1e-7) and np.allclose(Pp, Pj, rtol=1e-6, atol=1e-9), "фильтр: m⁻ / P⁻ ≠ совместному гауссовскому"
            assert abs(nll - nj) <= 1e-7 * abs(nj), "фильтр: NLL ≠ плотности совместного распределения"


def a_sigma(km):
    rng = np.random.default_rng(82560)
    ph = np.clip(rng.normal(0, 2.5, (200, 2)), -4, 4)
    for _ in range(10):
        psi = np.r_[rng.uniform(-3, 1, 3), rng.uniform(-1, 1, 6)]
        L11, L21, L22 = km.sig_arrays(psi, ph, 2)
        for g, r in zip((L11 ** 2, L11 * L21, L21 ** 2 + L22 ** 2), V.my_sigma(psi, ph, 2)):
            assert np.allclose(g, r, rtol=1e-12, atol=0.0), "Σ_i ≠ формуле Холецкого с экспонентой на диагонали"


def a_forecast(km):
    for k in (2, 1):
        th, e, psi, D = T.rand_case(82562 + k, k)
        fc, fp = km.forecast(D, 36, e, psi, k), km.forecast(D, 36, e, psi, k, point=True)
        mj, Pj = V.my_filter(k, D["f"], D["y1"], D["y2"], D["brk"], V.my_econ(th, k), V.my_sigma(psi, D["phit"], k))
        x, w = np.polynomial.hermite.hermgauss(80)
        ge = np.array([np.sum(w * np.exp(mj[i] + np.sqrt(2 * Pj[i]) * x)) / np.sqrt(np.pi) for i in range(36)])
        assert np.allclose(np.exp(fc["h"] - D["f"]), ge, rtol=1e-7), "прогноз: гауссова часть ≠ квадратуре E exp(u)"
        assert np.allclose(fp["h"], D["f"] + mj, atol=1e-7), "прогноз: diag ≠ f + m⁻"


def a_kT(km):
    rng = np.random.default_rng(82564)
    h = rng.normal(-3, 0.3, 500)
    Y = np.exp(h + 0.07 + rng.normal(0, 0.4, 500))
    assert abs(float(np.mean(1.0 - Y * np.exp(-(h + km.k_T(h, Y)))))) <= 1e-12, "k_T: производная QLIKE ≠ 0"


def a_std(km):
    rng = np.random.default_rng(82565)
    ph = rng.normal(5, 2, (100, 2))
    ph[70, 0] = 500.0
    Tn = np.arange(60)
    got = km.std_phi(ph, Tn)
    assert np.array_equal(got, np.clip((ph - ph[:60].mean(0)) / ph[:60].std(0, ddof=1), -4, 4)), "std_phi ≠ clip((φ − mean_T)/sd_T(ddof 1), ±4) по пулу"
    assert np.allclose(km.std_phi(ph * 3.0 + 7.0, Tn)[:60], got[:60], atol=1e-12), "std_phi: φ̃ не инвариантна к аффинному преобразованию"


def a_const(km):
    th, e, _, D = T.rand_case(82566, 2)
    psi = km.psi_const(e, 2)
    assert (psi[3:] == 0).all(), "psi_const: наклоны w ≠ 0 (Σ не постоянна)"


def a_best(km):
    fun = lambda x: float(3.0 * (x[0] ** 2 - 1.0) ** 2 + 0.3 * x[0])  # noqa: E731
    _, v, j, vals, _ = km._best(fun, [[1.05], [-1.05]], [(-3.0, 3.0)])
    assert j == 1 and v == min(vals), "_best: выбран не минимум цели"


def a_pen(km):
    th, e, psi, D = T.rand_case(82567, 2)
    w = psi[3:]
    d = km.nll_sig(psi, D, 30, e, 2) - KM._run(D, 30, e, psi, 2, 30)[0] / 30
    assert abs(d - 1e-3 * float(w @ w)) <= 1e-13, "штраф λ_w‖w‖² не 10⁻³‖w‖²"


def a_grad(km):
    g = km.grad_cd(lambda x: float(np.sum(x ** 3) + x[0] * x[1]), np.array([0.5, -1.0, 2.0]))
    assert np.allclose(g, [3 * 0.25 - 1.0, 3.5, 12.0], rtol=1e-8), "grad_cd ≠ аналитическому градиенту"


def a_gains(km):
    th, e, psi, D = T.rand_case(82568, 2)
    g1, gc = km.gains(D, 36, e, psi, 2)
    mp, Pp = V.my_filter(2, D["f"], D["y1"], D["y2"], D["brk"], V.my_econ(th, 2), V.my_sigma(psi, D["phit"], 2))
    Sg, H = V.my_sigma(psi, D["phit"], 2), np.array([1.0, e["b2"]])
    for i in range(36):
        R = np.array([[Sg[0][i], Sg[1][i]], [Sg[1][i], Sg[2][i]]])
        gain = np.linalg.solve(Pp[i] * np.outer(H, H) + R, H * Pp[i])
        assert abs(g1[i] - gain[0]) <= 1e-10 and abs(gc[i] - float(H @ gain)) <= 1e-10, "gains ≠ независимой формуле"


def a_pit_model(km, mp):
    """Боевой walk с подменённой моделью: порча будущего не должна менять прогноз ≤ d*."""
    mp.setattr(WW, "KM", km)
    V.pit_check(WW, V.world("pos", V.S["pos"]), V.sel(10, 40), mp, vs=("rk1",), seed=82570)


def a_recon_model(km, mp):
    mp.setattr(WW, "KM", km)
    Ds = V.world("pos", V.S["pos2"])
    V.restrict(mp, WW, V.sel(30))
    W = WW.walk(Ds, ("rk1", "rk1a"))
    for v in ("rk1", "rk1a"):
        df = WW.assemble(Ds, v, W[v])
        for a, (_, b, F) in V.recon(Ds, df, v).items():
            assert np.allclose(df["F"].to_numpy()[a:b], F, rtol=1e-8), "%s: F ≠ независимому восстановлению" % v


CHK = dict(filter=a_filter, sigma=a_sigma, forecast=a_forecast, kT=a_kT, std=a_std, const=a_const, best=a_best, pen=a_pen, grad=a_grad, gains=a_gains)
KF_SYS = ("m0 = c + al * m_prev + ga * s_prev", "m0 = c + al * m_prev - ga * s_prev")
# id: (пары, проверка, подстрока сообщения)
MM = {
    "RK-m01_znak_gamma": ([KF_SYS], "filter", "m⁻"),
    "RK-m02_P_bez_kvadrata_alpha": ([("P_ = al * al * P_prev + q", "P_ = al * P_prev + q")], "filter", "m⁻"),
    "RK-m03_korrelyaciya_oshibok_otbroshena": ([("s12, s22 = L11[i] * L21[i], L21[i] * L21[i] + L22[i] * L22[i]", "s12, s22 = 0.0, L21[i] * L21[i] + L22[i] * L22[i]")], "filter", "m⁻"),
    "RK-m04_nagruzka_b1_ne_1": ([("e1 = y1[i] - f[i] - m0", "e1 = y1[i] - f[i] - 1.1 * m0")], "filter", "фильтр"),
    "RK-m05_znak_potery_NLL": ([("nll += 0.5 * (np.log(det) + quad + k", "nll += 0.5 * (np.log(det) - quad + k")], "filter", "NLL"),
    "RK-m06_bez_poloviny_P": ([('(0.0 if point else 0.5 * Pp)', "0.0")], "forecast", "квадратуре"),
    "RK-m07_znak_poloviny_P": ([('(0.0 if point else 0.5 * Pp)', "(0.0 if point else -0.5 * Pp)")], "forecast", "квадратуре"),
    "RK-m08_point_ignoriruetsya": ([('(0.0 if point else 0.5 * Pp)', "0.5 * Pp")], "forecast", "diag"),
    "RK-m09_kT_znak": ([("np.log(np.mean(Y * np.exp(-h)))", "np.log(np.mean(Y * np.exp(h)))")], "kT", "k_T"),
    "RK-m10_kT_srednee_logov": ([("float(np.log(np.mean(Y * np.exp(-h))))", "float(np.mean(np.log(Y) - h))")], "kT", "k_T"),
    "RK-m11_std_phi_ddof0": ([("phi[T].std(0, ddof=1)", "phi[T].std(0, ddof=0)")], "std", "std_phi"),
    "RK-m12_std_phi_bez_centrirovaniya": ([("np.clip((phi - mu) / sd, -ZCLIP, ZCLIP)", "np.clip(phi / sd, -ZCLIP, ZCLIP)")], "std", "std_phi"),
    "RK-m13_std_phi_bez_obrezki": ([("np.clip((phi - mu) / sd, -ZCLIP, ZCLIP)", "(phi - mu) / sd")], "std", "std_phi"),
    "RK-m14_std_phi_vsya_vyborka": ([("mu, sd = phi[T].mean(0), phi[T].std(0, ddof=1)", "mu, sd = phi.mean(0), phi.std(0, ddof=1)")], "std", "std_phi"),
    "RK-m15_diagonal_L22_bez_exp": ([("np.exp(psi[2] + phi @ W[2])", "(psi[2] + phi @ W[2])")], "sigma", "Холецкого"),
    "RK-m16_diagonal_L11_bez_exp": ([("np.exp(psi[0] + phi @ W[0]), psi[1]", "(psi[0] + phi @ W[0]), psi[1]")], "sigma", "Холецкого"),
    "RK-m17_sigma_const_s_naklonom": ([("np.zeros(3 * PHI_P if k == 2 else PHI_P)", "np.full(3 * PHI_P if k == 2 else PHI_P, 0.01)")], "const", "psi_const"),
    "RK-m18_vybor_starta_maksimum": ([("key=lambda i: (vals[i] > min(vals) + 1e-12, i)", "key=lambda i: (vals[i] < max(vals) - 1e-12, i)")], "best", "_best"),
    "RK-m19_shtraf_snyat": ([(" + LAM_W * float(w @ w)", "")], "pen", "штраф"),
    "RK-m20_gradient_mnozhitel_2": ([("/ (2.0 * h)", "/ h")], "grad", "grad_cd"),
    "RK-m21_vesa_obshego_sdviga_bez_b2": ([("return g1, g1 + b2 * g2", "return g1, g1")], "gains", "gains"),
    "RK-m22_razryv_ne_uchten": ([("if i == 0 or brk[i]:", "if i == 0:")], "filter", "m⁻"),
    "RK-m23_apriori_posle_razryva_nol": ([("m0, P_ = c, q", "m0, P_ = 0.0, q")], "filter", "m⁻"),
}
PIT_MM = {   # мутанты «будущее в выпущенном прогнозе» / обучение на строках после D: ловит боевой PIT
    "RK-p01_tekushchaya_mera_v_prognoze": ([('h = D["f"][:n] + mp + (0.0 if point else 0.5 * Pp)', 'h = D["f"][:n] + mf + (0.0 if point else 0.5 * Pf)')], "pit", "порча будущего"),
    "RK-p02_obuchenie_econ_po_vsem_strokam": ([("return _run(D, nP, e, psi_const(e, k), k, nP)[0] / nP", "return _run(D, len(D['f']), e, psi_const(e, k), k, len(D['f']))[0] / nP")], "pit", "порча будущего"),
    "RK-p03_obuchenie_sigma_po_vsem_strokam": ([("return _run(D, nP, econ, psi, k, nP)[0] / nP + LAM_W", "return _run(D, len(D['f']), econ, psi, k, len(D['f']))[0] / nP + LAM_W")], "pit", "порча будущего"),
    "RK-p04_std_phi_vsya_vyborka_v_probege": ([("mu, sd = phi[T].mean(0), phi[T].std(0, ddof=1)", "mu, sd = phi.mean(0), phi.std(0, ddof=1)")], "pit", "порча будущего"),
}


@pytest.mark.parametrize("k", list(MM), ids=list(MM))
def test_model_mutant_caught(tmp_path, k):
    pairs, chk, why = MM[k]
    km = V.mutant(tmp_path, "wrk_model", pairs)
    with pytest.raises(AssertionError) as ei:
        CHK[chk](km)
    assert why in str(ei.value), "поймана не по своей причине: %s" % str(ei.value)[:120]


@pytest.mark.parametrize("k", list(PIT_MM), ids=list(PIT_MM))
def test_model_mutant_with_future_caught_by_walk_pit(tmp_path, monkeypatch, k):
    pairs, _, why = PIT_MM[k]
    km = V.mutant(tmp_path, "wrk_model", pairs)
    with pytest.raises(AssertionError) as ei:
        a_pit_model(km, monkeypatch)
    assert why in str(ei.value), "поймана не по своей причине: %s" % str(ei.value)[:120]


def test_control_copy_clean(tmp_path, monkeypatch):
    km = V.mutant(tmp_path, "wrk_model", [], "ctl")
    for f in CHK.values():
        f(km)
    a_pit_model(km, monkeypatch)
    monkeypatch.undo()
    a_recon_model(km, monkeypatch)


def test_smoothing_in_issued_forecast_caught_by_pit(monkeypatch):
    """Сглаживание Рауха — Тунга — Штрибеля (по мерам до конца месяца) вместо фильтрации в выпущенном прогнозе: h = f + m_сглаж + ½P⁻."""
    orig = KM.forecast

    def smoothed(D, n, econ, psi, k, point=False):
        fc = orig(D, n, econ, psi, k, point)
        mp, Pp, mf, Pf = fc["mp"], fc["Pp"], fc["mf"], fc["Pf"]
        ms = mf.copy()
        for i in range(n - 2, -1, -1):
            if not D["brk"][i + 1]:
                ms[i] = mf[i] + econ["al"] * Pf[i] / Pp[i + 1] * (ms[i + 1] - mp[i + 1])
        return dict(fc, h=D["f"][:n] + ms + (0.0 if point else 0.5 * Pp))

    monkeypatch.setattr(KM, "forecast", smoothed)
    with pytest.raises(AssertionError) as ei:
        V.pit_check(WW, V.world("pos", V.S["pos"]), V.sel(10, 40), monkeypatch, vs=("rk1",), seed=82571)
    assert "порча будущего" in str(ei.value)


# ---------- мутанты генератора и оракула (`wrk_syn`) ----------

def a_oracle(ks):
    Ds = ks.gen(V.F0(), "pos", V.S["oracle"])
    O = ks.oracle(Ds)
    j = 1500
    C = dict(Ds, y1=Ds["y1"].copy(), y2=Ds["y2"].copy())
    rng = np.random.default_rng(82572)
    C["y1"][j:] += rng.normal(0, 2, len(C["y1"]) - j)
    C["y2"][j:] += rng.normal(0, 2, len(C["y2"]) - j)
    assert np.array_equal(ks.oracle(C)[: j + 1], O[: j + 1]), "оракул видит меры будущего (прогноз строки j не должен зависеть от мер строк ≥ j)"


def a_null(ks):
    Ds = ks.gen(V.F0(), "null", V.S["null"])
    r = np.log(Ds["rv"] / Ds["FA"])
    assert abs(r.mean() + 0.125) < 0.04 and abs(r.var() - 0.25) < 0.04, "нулевой мир: закон цели ≠ N(−0,125; 0,25)"


def a_simple(ks):
    L = ks.gen(V.F0(), "simple", V.S["simple"])["true"]["L"]
    assert all((a == a[0]).all() for a in L), "simple: Σ генератора не постоянна"


def a_transition(ks):
    Ds = ks.gen(V.F0(), "pos", V.S["pos"])
    w, u, f, y1 = Ds["true"]["w"], Ds["true"]["u"], Ds["f"], Ds["y1"]
    i = np.flatnonzero(~Ds["brk"])
    resid = u[i] - (w["c"] + w["al"] * u[i - 1] + w["ga"] * (y1[i - 1] - f[i - 1]))
    assert abs(resid.std() - np.sqrt(w["q"])) < 0.01 and abs(resid.mean()) < 0.02, "переход генератора ≠ u' = c + αu + γs + η"


SM_ = {
    "RK-s01_orakul_s_tekushchej_meroj": ([('np.exp(Ds["f"] + out[0] + 0.5 * out[1]) * kappa', 'np.exp(Ds["f"] + out[2] + 0.5 * out[3]) * kappa')], a_oracle, "оракул видит"),
    "RK-s02_nulevoj_mir_c_nol": ([("jump=None, c=-0.125)", "jump=None, c=0.0)")], a_null, "нулевой мир"),
    "RK-s03_simple_s_naklonami": ([('"simple": dict(al=0.6, ga=-0.25, q=0.05, W=Z3,', '"simple": dict(al=0.6, ga=-0.25, q=0.05, W=W_POS,')], a_simple, "simple"),
    "RK-s04_perehod_znak_gamma": ([('w["ga"] * (y1[i - 1] - f[i - 1])', '-w["ga"] * (y1[i - 1] - f[i - 1])')], a_transition, "переход генератора"),
}


@pytest.mark.parametrize("k", list(SM_), ids=list(SM_))
def test_syn_mutant_caught(tmp_path, k):
    pairs, chk, why = SM_[k]
    ks = V.mutant(tmp_path, "wrk_syn", pairs)
    with pytest.raises(AssertionError) as ei:
        chk(ks)
    assert why in str(ei.value), "поймана не по своей причине: %s" % str(ei.value)[:120]


def test_syn_control_copy_clean(tmp_path):
    ks = V.mutant(tmp_path, "wrk_syn", [], "ctl")
    for chk in (a_oracle, a_null, a_simple, a_transition):
        chk(ks)


def test_nn_recon_catches_wrong_model_even_without_future(tmp_path, monkeypatch):
    """Восстановление F ловит ошибку формулы прогноза в боевом проходе (мутант: без ½P⁻), где PIT молчит."""
    km = V.mutant(tmp_path, "wrk_model", [MM["RK-m06_bez_poloviny_P"][0][0]])
    with pytest.raises(AssertionError) as ei:
        a_recon_model(km, monkeypatch)
    assert "восстановлению" in str(ei.value)
