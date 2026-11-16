"""W5-P, мутации проверяющего (MP1–MP20 из `docs/otchety/harj_struct/W5/P/RISKS.md`): каждая падает на мутанте (проверка `a_*` из `test_s18_wp_ver.py`), честный код — в нём же.
Подмены — monkeypatch (восстанавливаются) или копия `wp_walk.py` в tmp_path; дерево и выходы W5/P не правятся. Мир — синтетика, реальная RV не читается.
Не покрыты (кода в `wp_*` ещё нет, статистик / оценщик — стадия 3): MP12 (знак Δ, база), MP16 (Холм N), MP17 (среднее годовых), MP18 (число в отчёте)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import test_s18_wp_ver as V
from test_s18_wp_ver import M, PM, S, W, WK

CAUGHT = (Exception, SystemExit)


def mp(fn, *a):
    with pytest.raises(CAUGHT) as ei:
        fn(*a)
    print("ПОЙМАН %s: %s" % (type(ei.value).__name__, str(ei.value)[:90]))


def _ridge_quads_free(th):
    s = np.zeros_like(th)
    s[1:4] = th[1:4]
    return s


def _ridge_linear_free(th):
    s = np.zeros_like(th)
    s[4:] = th[4:]
    return s


@pytest.mark.parametrize("ridge", [_ridge_quads_free, _ridge_linear_free], ids=["MP1a_kvadraty_bez_shtrafa", "MP1b_linejnye_bez_shtrafa"])
def test_mp1_penalty_asymmetry(monkeypatch, ridge):
    monkeypatch.setattr(M, "_ridge", ridge)
    mp(V.a_fit_ref, V.world("quad"))


def _quad_drop(X):
    return np.hstack([X, X[:, 1:3] ** 2])


def _quad_inter(X):
    return np.hstack([X, X[:, 1:] ** 2, (X[:, 1] * X[:, 2])[:, None]])


def _quad_centered(X):
    q = X[:, 1:] ** 2
    return np.hstack([X, q - q.mean(0)])


def _quad_cap9(X):
    return np.hstack([X, np.minimum(X[:, 1:] ** 2, 9.0)])


@pytest.mark.parametrize("q", [_quad_drop, _quad_inter, _quad_centered, _quad_cap9], ids=["MP2a_6_stolbcov", "MP2b_vzaimodejstvie", "MP4a_tsentr_po_svoej_matritse", "MP4b_srez_kvadrata"])
def test_mp2_mp4_form_and_builder(monkeypatch, q):
    monkeypatch.setattr(PM, "quad", q)
    mp(V.a_form, V.world("quad"))


def test_mp2c_p2_sigma_depends_on_x(monkeypatch):
    monkeypatch.setitem(W.VARS["wp2"], "xs", "full")
    mp(V.a_p2, V.world("quad"))


def test_mp4c_z_not_clipped(monkeypatch):
    monkeypatch.setattr(M, "ZCLIP", 1e9)
    mp(V.a_form, V.world("quad"))


def test_mp4d_t_and_r_different_builders(tmp_path):
    m = V.mutant_module(tmp_path, ("return PM.quad(XT), PM.quad(XR)", "return PM.quad(XT), PM.quad(XR) * 0.9"))
    mp(V.a_form, V.world("quad"), m)


def test_mp3a_lambda_ten_times_in_point(monkeypatch):
    ofp = M.fit_point
    monkeypatch.setattr(M, "fit_point", lambda X, U, lam=None: ofp(X, U, 1e-2))
    mp(V.a_fit_ref, V.world("quad"))


def test_mp3b_lambda_ten_times_in_dist2(monkeypatch):
    old = PM.fit_dist2
    monkeypatch.setattr(PM, "fit_dist2", lambda Xb, Xs, e, lam=None: old(Xb, Xs, e, 1e-2))
    mp(V.a_fit_ref, V.world("quad"))


@pytest.mark.parametrize("key,val", [("ftol", 1e-4), ("maxiter", 500)], ids=["MP3c_ftol", "MP3d_maxiter"])
def test_mp3_optimizer_settings(monkeypatch, key, val):
    monkeypatch.setitem(M.OPT, key, val)
    mp(V.a_gates)


def test_mp3e_lam_constant_changed(monkeypatch):
    monkeypatch.setattr(PM, "LAM", 1e-2)
    mp(V.a_gates)


def _cal_noclip(hT, UT, hR):
    k = float(np.log(np.mean(UT * np.exp(-hT))))
    return k + hR, k, 0


def _cal_wide(hT, UT, hR):
    k = float(np.log(np.mean(UT * np.exp(-hT))))
    return k + np.clip(hR, hT.min() - 1, hT.max() + 1), k, 0


def _cal_k_without_h(hT, UT, hR):
    k = float(np.log(np.mean(UT)))
    return k + np.clip(hR, hT.min(), hT.max()), k, int(np.sum(np.clip(hR, hT.min(), hT.max()) != hR))


@pytest.mark.parametrize("cal", [_cal_noclip, _cal_wide, _cal_k_without_h], ids=["MP5a_bez_obrezki", "MP5b_shirokaya_obrezka", "MP6d_k_bez_exp_minus_h"])
def test_mp5_mp6_calibration(monkeypatch, cal):
    monkeypatch.setattr(M, "calibrate", cal)
    mp(V.a_calibrate)
    mp(V.a_clip, V.world("quad"))


def _shape(f):
    def sh(kind, p, Xb, Xs=None):
        if kind == "dist2":
            b, s = p
            return f(Xb @ b, np.exp(2.0 * (Xs @ s)), Xs @ s)
        return M.shape(kind, p, Xb)
    return sh


@pytest.mark.parametrize("f", [lambda m, v, s: m, lambda m, v, s: m + 0.5 * np.exp(s), lambda m, v, s: m + v], ids=["MP6a_bez_sigma2_2", "MP6b_sigma_vmesto_sigma2", "MP6c_sigma2_vmesto_sigma2_2"])
def test_mp6_dist2_correction(monkeypatch, f):
    monkeypatch.setattr(PM, "shape", _shape(f))
    mp(V.a_shape_known)


def test_mp7_solver_fallback_to_start(monkeypatch):
    monkeypatch.setattr(M, "_solve", lambda fun, th0, args, what: th0)
    mp(V.a_solver_refusal)


def test_mp8a_zero_quads_with_double_penalty(monkeypatch):
    ofp = M.fit_point
    monkeypatch.setattr(M, "fit_point", lambda X, U, lam=M.LAM: ofp(X, U, 2 * lam if X.shape[1] == 7 else lam))
    mp(V.a_nest, V.world("quad"))


def test_mp8b_declared_tolerance_loosened(monkeypatch):
    monkeypatch.setattr(V.C, "TOL_NEST0", 1e-6)
    mp(V.a_gates)


def _noise_free(D, G, seed):
    return D["F0"] * np.exp(S.m_of(D, G) - 0.5 * S.S0 ** 2)


@pytest.mark.parametrize("name", ["oracle", "sign", "real_rv"], ids=["MP9a_orakul_podstavlen", "MP9b_znak_istiny", "MP9c_realnaya_RV"])
def test_mp9_synthetic_world(monkeypatch, name):
    if name == "oracle":
        monkeypatch.setattr(S, "_world", _noise_free)
    elif name == "sign":
        monkeypatch.setattr(S, "G_Q", -S.G_Q)
    else:
        monkeypatch.setattr(S, "_world", lambda D, G, seed: D["rv"])
    mp(V.a_syn)


def test_mp10a_closed_plus_one_guard_removed(tmp_path):
    m = V.mutant_module(tmp_path, ('if len(P) and D["tp"][P].max() > D["d"][a]:', "if False:"))
    mp(V.a_pit, V.world("quad"), m)


def _std_all(ZT, ZR):
    Z = np.vstack([np.atleast_2d(ZT), np.atleast_2d(ZR)])
    mu, sd = Z.mean(0), Z.std(0, ddof=1)
    f = lambda A: np.hstack([np.ones((len(A), 1)), np.clip((np.atleast_2d(A) - mu) / sd, -4, 4)])  # noqa: E731
    return f(ZT), f(ZR)


def test_mp10b_standardization_includes_current_month(monkeypatch):
    monkeypatch.setattr(M, "std", _std_all)
    mp(V.a_pit, V.world("quad"))


def _shifts(Ds):
    st = V.WKD.load(V.WKD.OUT)
    zs, pos = np.column_stack([st[c] for c in V.WKD.ZCOLS]), Ds["pos"]

    def lag(k):
        out = np.full((len(pos), 3), np.nan)
        ok = pos - k >= 0
        out[ok] = zs[pos[ok] - k]
        return out
    ffill = pd.DataFrame(lag(252)).bfill().to_numpy()
    return {"MP11a_sdvig_0": Ds["Z"]["main"].copy(), "MP11b_np_roll_strok": np.roll(Ds["Z"]["main"], 252, axis=0), "MP11c_ffill_nachala": ffill, "MP11d_251": lag(251), "MP11e_253": lag(253)}


@pytest.mark.parametrize("key", ["MP11a_sdvig_0", "MP11b_np_roll_strok", "MP11c_ffill_nachala", "MP11d_251", "MP11e_253"])
def test_mp11_control_shift(key):
    Ds = V.world("quad")
    mp(V.a_shift, dict(Ds, Z=dict(Ds["Z"], shift=_shifts(Ds)[key])))


def test_mp13_constant_instead_of_form(monkeypatch):
    def const(v, QT, QR, e, U):
        return np.zeros(QT.shape[1]), np.zeros(len(QT)), np.zeros(len(QR)), np.zeros(QT.shape[1])
    monkeypatch.setattr(W, "_fit", const)
    mp(V.a_const_form, V.world("quad"))


def test_mp3f_p1s_scale_with_future_or_ddof0(tmp_path):
    for i, new in enumerate(("sd = np.vstack([QT, QR]).std(axis=0, ddof=1)", "sd = QT.std(axis=0, ddof=0)")):
        m = V.mutant_module(tmp_path, ("sd = QT.std(axis=0, ddof=1)", new), name="wp_walk_mut_s%d" % i)
        mp(V.a_p1s, V.world("quad"), m)


def test_mp14_review_note_removed():
    good = V.json.loads((V.DOC / "REG.json").read_text())["note"]
    assert V.text_ok(good)
    assert not V.text_ok(good.replace("после просмотра", "после обзора")) and not V.text_ok(good.replace("не независимое подтверждение", "подтверждение"))
    assert not V.text_ok(good.replace("0,212582", ""))


@pytest.mark.parametrize("add,name", [("\nTHR = 0.212582", "wp_walk"), ('\nP = "EXPLORE/K_QUAD/x.parquet"', "wp_walk"), ("\nq = KS.qlike(a, b)", "wp_walk"), ('\nx = D["rv"]', "wp_syn")],
                         ids=["MP14b_porog_prosmotra", "MP15_ryad_prosmotra_kak_vhod", "MP20a_poteri_do_registratsii", "MP20b_rv_v_sinteze"])
def test_mp14_mp15_mp20_source_scans(add, name):
    src = (V.ROOT / "models_v2/s18" / (name + ".py")).read_text()
    assert V.scan_src(src, name) == []
    assert V.scan_src(src + add, name) != []


@pytest.mark.parametrize("pair", [("if var not in VARS:", "if var not in {**VARS, **CHK}:"), ('REG.require("P", VARS[var]["id"])', "pass"), ("if f.exists():", "if False:")],
                         ids=["MP19a_ryad_proverki_zapisyvaetsya", "MP19b_bez_registratsii", "MP19c_perezapis"])
def test_mp19_run_guards(tmp_path, pair):
    m = V.mutant_module(tmp_path, pair)
    mp(V.a_run, m, tmp_path)
