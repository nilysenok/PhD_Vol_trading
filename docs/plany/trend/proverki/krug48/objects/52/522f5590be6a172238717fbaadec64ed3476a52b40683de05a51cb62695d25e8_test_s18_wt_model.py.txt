"""W8-T, проверки тестировщика модели `wt_model` (карточка W8/T/CARD.md разд. 3; DIFF.md разд. 5): известный ответ и мутанты.
Seeds тестировщика: 67001…67009 (данные), 67011…67039 (поиск случая с двумя минимумами) — см. `tests/wt_tlib.py`. Только синтетика (случайные ряды numpy); реальных данных нет.
Известный ответ: диагональный класс = W6-Q2 (`wq_model.fit_ln`), v = e_j → гребень на [1, z̃, z̃_j²/s_j], λ_Q → ∞ = путь без квадратов (Q2L), цель J со штрафом λ_Q‖M̃‖_F² (= c²), градиент профиля = численному,
a не штрафуется, ‖v‖ = 1, 13 фиксированных стартов, выбор — минимум J (равные ≤ 1e-12 — первый старт), детерминизм."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from models_v2.s18 import wk_model as M
from models_v2.s18 import wq_model as QM
from models_v2.s18 import wt_model as TM0
from wt_tlib import mp, load_mutant

LAMV = np.array([0.0, 0.25, 0.25, 0.25, 0.5])
VT = np.array([2.0, 1.0, -2.0]) / 3.0
_C: dict = {}


def data(seed: int, rank1: bool = True, n: int = 500, noise: float = 0.3):
    """XT = [1, z̃] (`wk_model.std`), W = z̃/√s — независимо от `wcoords`; e = ε."""
    rng = np.random.default_rng(seed)
    Z = rng.multivariate_normal(np.zeros(3), [[1, .3, .2], [.3, 1, .25], [.2, .25, 1]], n)
    XT = M.std(Z, Z[:1])[0]
    s = (XT[:, 1:] ** 2).std(axis=0, ddof=1)
    W = XT[:, 1:] / np.sqrt(s)
    e = 0.1 * XT[:, 1] + 0.05 * XT[:, 2] + (0.3 * (W @ VT) ** 2 if rank1 else 0.0) + noise * rng.standard_normal(n) - 0.05
    return XT, W, s, e


def ridge(A, W, v, e, lam=LAMV):
    """Независимый внутренний гребень: -> (θ, J)."""
    X = np.column_stack([A, (W @ v) ** 2])
    n = len(e)
    th = np.linalg.solve(X.T @ X / n + np.diag(2.0 * lam), X.T @ e / n)
    r = e - X @ th
    return th, 0.5 * np.mean(r * r) + lam @ (th * th)


def two_minima():
    """Случай (seed ≥ 67011), где значения J по 13 стартам различаются > 1e-6 (первый старт не оптимум) — на честной `wt_model`."""
    if "two" not in _C:
        for sd in range(67011, 67040):
            XT, W, _, e = data(sd, rank1=False, n=300, noise=0.5)
            Js = np.array([TM0.fit_r1(XT, W, e, LAMV, TM0.STARTS[i:i + 1])["J"] for i in range(13)])
            if Js.max() - Js.min() > 1e-6 and int(np.argmin(Js)) != 0:
                _C["two"] = (sd, XT, W, e)
                break
        assert "two" in _C, "не найден случай с двумя минимумами (seeds 67011…67039)"
    return _C["two"]


def a_lam(TM):
    assert (TM.LAM_L, TM.LAM_Q) == (0.25, 0.5)
    assert np.array_equal(TM.lam_vec(0.25, 0.5), LAMV), "вектор штрафа [0, λ_L×3, λ_Q] (a не штрафуется; c — λ_Q)"


def a_wcoords(TM):
    XT, W, s, _ = data(67001)
    WT, WR, s2 = TM.wcoords(XT, XT[:7])
    assert np.allclose(WT, W, atol=1e-13) and np.allclose(WR, W[:7], atol=1e-13) and np.allclose(s2, s, atol=1e-13), "w = z̃/√s, s = sd_T(z̃²)"
    assert np.allclose(WT ** 2, XT[:, 1:] ** 2 / s, atol=1e-12), "w_j² = столбцы z̃²/s W6-Q2"


def a_axial_and_diag(TM):
    for sd, r1 in ((67002, True), (67003, False)):
        XT, W, s, e = data(sd, r1)
        QT = np.column_stack([XT, XT[:, 1:] ** 2 / s])
        lq = np.r_[LAMV[:4], np.full(3, 0.5)]
        for j in range(3):
            th = TM.inner(XT, W[:, j] ** 2, e, LAMV)[0]
            ref = QM.fit_ln(np.column_stack([XT, QT[:, 4 + j]]), e, np.r_[LAMV[:4], 0.5])
            assert np.max(np.abs(th - ref)) <= 1e-12, "v = e_j: гребень T ≠ wq_model.fit_ln на [1, z̃, z̃_j²/s_j]"
        b = QM.fit_ln(QT, e, lq)
        assert np.max(np.abs(TM.fit_diag_lbfgs(XT, W, e, LAMV) - b)) <= 1e-8, "диагональный класс (L-BFGS из 13 стартов) ≠ W6-Q2 (замкнутая форма)"
        jq = 0.5 * np.mean((e - QT @ b) ** 2) + lq @ (b * b)
        assert abs(TM.obj_M(XT, W, e, b[:4], np.diag(b[4:]), LAMV) - jq) <= 1e-13, "цель J при диагональной M̃ ≠ цель Q2"


def a_objective_and_foc(TM):
    XT, W, s, e = data(67004)
    f = TM.fit_r1(XT, W, e, LAMV)
    th, v = f["theta"], f["v"]
    c = th[4]
    r = e - XT @ th[:4] - c * (W @ v) ** 2
    jhand = 0.5 * np.mean(r * r) + 0.25 * np.sum(th[1:4] ** 2) + 0.5 * c ** 2          # ‖c·vv'‖_F² = c² (руками)
    assert abs(f["J"] - jhand) <= 1e-13, "J ≠ ½mean(ε−h)² + λ_L‖b‖² + λ_Q c²"
    assert abs(TM.obj_M(XT, W, e, th[:4], c * np.outer(v, v), LAMV) - jhand) <= 1e-13 and abs(np.sum((c * np.outer(v, v)) ** 2) - c * c) <= 1e-13
    X = np.column_stack([XT, (W @ v) ** 2])
    g = -X.T @ (e - X @ th) / len(e) + 2.0 * LAMV * th
    assert np.max(np.abs(g)) <= 1e-9, "условие первого порядка (штраф 2λθ, a без штрафа, c — c²)"
    assert abs(f["J"] - ridge(XT, W, v, e)[1]) <= 1e-13 and abs(np.linalg.norm(v) - 1) <= 1e-12 and v[np.argmax(np.abs(v))] > 0, "‖v‖ = 1, канонический знак"
    e2 = e + 3.0
    t2 = TM.inner(XT, (W @ v) ** 2, e2, LAMV)[0]
    t1 = TM.inner(XT, (W @ v) ** 2, e, LAMV)[0]
    assert abs(t2[0] - t1[0] - 3.0) <= 1e-9 and np.max(np.abs(t2[1:] - t1[1:])) <= 1e-9, "a не штрафуется: e + 3 → a + 3, остальное прежнее"


def a_gradient_and_local_min(TM):
    XT, W, _, e = data(67005)
    u = np.random.default_rng(67006).normal(size=3)
    g = TM.profile(u, XT, W, e, LAMV)[1]
    gn = np.array([(ridge(XT, W, (u + h) / np.linalg.norm(u + h), e)[1] - ridge(XT, W, (u - h) / np.linalg.norm(u - h), e)[1]) / 2e-5 for h in 1e-5 * np.eye(3)])
    assert np.max(np.abs(g - gn)) / np.max(np.abs(g)) <= 1e-6, "аналитический градиент профиля ≠ численному"
    f = TM.fit_r1(XT, W, e, LAMV)
    assert TM.tangent_grad(f["v"], XT, W, e, LAMV) <= 1e-8
    rng = np.random.default_rng(67007)
    for _ in range(20):
        v2 = f["v"] + 1e-3 * rng.normal(size=3)
        assert ridge(XT, W, v2 / np.linalg.norm(v2), e)[1] >= f["J"] - 1e-12, "v не локальный минимум"


def a_starts_and_selection(TM):
    exp = set()
    for s in itertools.product((-1, 0, 1), repeat=3):
        if any(s):
            f1 = next(x for x in s if x)
            exp.add(tuple(np.round(np.array(s if f1 > 0 else tuple(-x for x in s), float) / np.linalg.norm(s), 12)))
    got = {tuple(np.round(r if next(x for x in r if abs(x) > 1e-12) > 0 else -r, 12)) for r in TM.STARTS}
    assert TM.STARTS.shape == (13, 3) and got == exp and np.allclose(np.linalg.norm(TM.STARTS, axis=1), 1.0, atol=1e-13), "13 фиксированных направлений {−1,0,1}³ / ±"
    assert np.array_equal(TM.fit_r1.__defaults__[0], TM.STARTS), "умолчание fit_r1 — тот же список"
    _, XT, W, e = two_minima()
    Ji = np.array([TM.fit_r1(XT, W, e, LAMV, TM.STARTS[i:i + 1])["J"] for i in range(13)])
    f = TM.fit_r1(XT, W, e, LAMV)
    first = int(np.flatnonzero(Ji <= Ji.min() + 1e-12)[0])
    assert abs(f["J"] - Ji.min()) <= 1e-12 and f["start"] == first, "выбор — минимум J по T; равные ≤ 1e-12 — первый старт"
    f2 = TM.fit_r1(XT, W, e, LAMV)
    assert f["theta"].tobytes() == f2["theta"].tobytes() and f["v"].tobytes() == f2["v"].tobytes() and f["start"] == f2["start"], "не детерминирован"


def a_recovery_and_offdiag(TM):
    XT, W, _, e = data(67008, noise=0.15, n=900)
    f = TM.fit_r1(XT, W, e, LAMV)
    assert abs(f["v"] @ VT) >= 0.95 and f["theta"][4] > 0, "известный ответ: направление ранга 1 и знак c"
    th, v = f["theta"], f["v"]
    cross = 2 * th[4] * sum(v[i] * v[j] * W[:, i] * W[:, j] for i, j in ((0, 1), (0, 2), (1, 2)))
    d = TM.h_r1(XT, W, th, v) - TM.h_offdiag0(XT, W, th, v)
    assert np.max(np.abs(d - cross)) <= 1e-12 and np.max(np.abs(cross)) > 0.01, "T1d = T1 минус перекрёстные члены 2c Σ_{i<j} v_i v_j w_i w_j"
    for j in range(3):
        ax = np.eye(3)[j]
        assert TM.h_r1(XT, W, th, ax).tobytes() == TM.h_offdiag0(XT, W, th, ax).tobytes(), "осевая v: T1d ≡ T побитно"


def a_lambda_inf(TM):
    XT, W, _, e = data(67009, rank1=False)
    f = TM.fit_r1(XT, W, e, TM.lam_vec(0.25, 1e12))
    ref = QM.fit_ln(XT, e, QM.lam_vec(0.25, np.inf, 4))
    assert np.max(np.abs(f["theta"][:4] - ref)) <= 1e-8 and abs(f["theta"][4]) <= 1e-9, "λ_Q → ∞ = путь без квадратов (Q2L)"


CHECKS = [a_lam, a_wcoords, a_axial_and_diag, a_objective_and_foc, a_gradient_and_local_min, a_starts_and_selection, a_recovery_and_offdiag, a_lambda_inf]


@pytest.mark.parametrize("fn", CHECKS, ids=lambda f: f.__name__)
def test_honest(fn):
    fn(TM0)


MUT = {
    "M01_shtraf_L1_vmesto_F2": [("lam[4] * np.sum(Mt * Mt)", "lam[4] * np.sum(np.abs(Mt))")],
    "M02_bez_perenormirovki_w": [("r = np.sqrt(s)", "r = np.ones(3)")],
    "M03_ridge_bez_mnozhitelya_2": [("np.diag(2.0 * lam)", "np.diag(lam)")],
    "M04_J_bez_shtrafa_na_c": [("+ lam @ (th * th)", "+ lam[:4] @ (th[:4] * th[:4])")],
    "M05_a_shtrafuetsya": [("np.r_[0.0, np.full(3, lL), lQ]", "np.r_[lL, np.full(3, lL), lQ]")],
    "M06_shtraf_c_raven_lambda_L": [("np.r_[0.0, np.full(3, lL), lQ]", "np.r_[0.0, np.full(3, lL), lL]")],
    "M07_v_ne_edinichnyj": [("v = np.asarray(v, float) / np.linalg.norm(v)", "v = np.asarray(v, float)")],
    "M08_starty_sluchajnye": [("STARTS = np.array([np.array(s, float) / np.linalg.norm(s) for s in _S])", "STARTS = np.array([np.random.default_rng().normal(size=3) for s in _S])")],
    "M09_tri_starta": [("STARTS = np.array([np.array(s, float) / np.linalg.norm(s) for s in _S])", "STARTS = np.array([np.array(s, float) / np.linalg.norm(s) for s in _S[:3]])")],
    "M10_vybor_po_maksimumu_J": [("i = int(np.flatnonzero(Js <= Js.min() + TIE)[0])", "i = int(np.argmax(Js))")],
    "M11_vybor_pervogo_starta": [("i = int(np.flatnonzero(Js <= Js.min() + TIE)[0])", "i = 0")],
    "M12_pri_ravenstve_poslednij": [("Js.min() + TIE)[0])", "Js.min() + TIE)[-1])")],
    "M13_dopusk_ravenstva_1e3": [("TOL_G, TIE = 1e-8, 1e-12", "TOL_G, TIE = 1e-8, 1e-3")],
    "M14_ne_determinirovan": [("        u = u0\n", "        u = u0 + 1e-3 * np.random.standard_normal(3)\n")],
    "M15_gradient_bez_mnozhitelya_2": [("gv = -2.0 * th[4]", "gv = -th[4]")],
    "M16_gradient_bez_proekcii": [("(gv - v * (v @ gv)) / nu", "gv / nu")],
    "M17_T1d_ne_vyklyuchen": [("return A @ th[:4] + th[4] * ((W * W) @ (v * v))", "p = W @ v\n    return A @ th[:4] + th[4] * (p * p)")],
    "M18_T1d_bez_kvadrata_v": [("th[4] * ((W * W) @ (v * v))", "th[4] * ((W * W) @ np.abs(v))")],
}


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_mutants(k, tmp_path):
    TMm = load_mutant("wt_model", MUT[k], tmp_path)
    mp(lambda: [fn(TMm) for fn in CHECKS])
