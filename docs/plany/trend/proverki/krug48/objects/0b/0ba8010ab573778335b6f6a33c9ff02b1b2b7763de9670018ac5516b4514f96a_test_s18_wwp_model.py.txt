"""W15-WP, тестировщик: `wwp_model` (цель, блоки, решатель) — независимая проверка оптимума своей записью (`s18_wwp_helpers.opt_cert`) и мутанты (копии в tmp_path).
Мутанты (RISKS.md №): 1 (max без Ū_b), 2 (блоки от начала), 3 (малый остаток отдельным блоком), 4 (мягкий max), 5 (γ ≠ 0,5), 6 (γ = 0 общим решателем), 10 (θ = 0 без проверки; linprog без Σ y = γ),
11 (полировка без сертификата, ослабленные допуски), штраф на свободном члене. Seeds: 86020… (миры решателя)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize

import s18_wwp_helpers as H
from models_v2.s18 import wq_model as QM
from models_v2.s18 import wwp_model as WM

guard = H.guard
G5 = 0.5
HOST = "wwp_model"


def worlds():
    """Четыре мира (n = 1300 — не кратно 126): стационарный, обращённый каждый 3-й блок, обращён последний блок, ослаблен последний блок."""
    n, B = 1300, 126
    sg = [lambda i: 1.0, lambda i: -1.0 if (i // B) % 3 == 2 else 1.0, lambda i: -1.0 if i >= n - B else 1.0, lambda i: 0.2 if i >= n - B else 1.0]
    return [H.world_xu(n, 0.15, 86020 + k, s) for k, s in enumerate(sg)]


# ---------------------------------------------------------------- проверки (честный код проходит, мутант падает)
def chk_blocks(M, sizes=(630, 700, 755, 1300, 2190)):
    for n in sizes:
        lab = M.blocks(n)
        assert np.array_equal(lab, H.my_labels(n)), "блоки n = %d ≠ своей разметке (от конца по 126, остаток — к старшему)" % n
        nb = np.bincount(lab)
        assert nb.sum() == n and (nb[1:] == 126).all() and 126 <= nb[0] < 252, "размеры блоков n = %d: %s" % (n, nb[:3])
        assert (lab[-126:] == lab[-1]).all() and lab[-127] == lab[-1] - 1, "последний блок ≠ 126 последним парам"


def opposite_blocks():
    """Два блока по 126 (n = 252): U постоянна по блоку (0,5 и 1,05), x̃ = ±1 поровну в блоке → ∇G_b(0) = (1 − U_b, 0), направления противоположны, оптимум θ̂ = (θ̂₀ ≠ 0, 0).
    Без условия Σ y = γ линейная допустимость в θ = 0 выполняется (y₂ = 2,25), с условием — нет (нужно c₁ ≥ 0,25 и c₁ + c₂ = 1 при c₂ = 10 c₁)."""
    z = np.tile([1.0, -1.0], 126)
    return np.column_stack([np.ones(252), z]), np.r_[np.full(126, 0.5), np.full(126, 1.05)]


def chk_optimum_opposite(M):
    X, U = opposite_blocks()
    lab = H.my_labels(252)
    th, _ = M.fit(X, U, G5, lab)
    c = H.opt_cert(th, X, U, lab, G5)
    assert c["stat"] <= 1e-9 and c["inc"] >= -1e-13, "θ̂ = %s не оптимум: стационарность %.1e, прирост %.1e" % (th, c["stat"], c["inc"])


def chk_optimum(M, tol_st=1e-9):
    for X, U in worlds():
        lab = H.my_labels(len(U))
        th, info = M.fit(X, U, G5, lab)
        c = H.opt_cert(th, X, U, lab, G5)
        assert c["stat"] <= tol_st, "стационарность %.1e (путь %s)" % (c["stat"], info["path"])
        assert c["inc"] >= -1e-13, "J(θ̂ + δ) < J(θ̂): %.1e" % c["inc"]
        assert np.isnan(c["J_ref"]) or c["J"] <= c["J_ref"] + 1e-9, "J(θ̂) = %.12f > опорный SLSQP %.12f" % (c["J"], c["J_ref"])


def chk_gamma0(M):
    X, U = H.world_xu(900, 0.10, 86024)
    th0 = QM.fit_point(X, U, np.r_[0.0, H.LAM])
    thg = M.fit(X, U, 0.0)[0]
    assert thg.tobytes() == th0.tobytes(), "γ = 0 ≠ fit_point побитно"
    assert M.fit(X, U, 0.0)[1]["path"] == "fit_point", "γ = 0 не через fit_point"


def chk_constants(M):
    assert M.GAMMA == 0.5 and M.LAM_L == 0.25 and M.BLOCK == 126, "γ / λ / блок: %s %s %s" % (M.GAMMA, M.LAM_L, M.BLOCK)


# ---------------------------------------------------------------- честный код
def test_honest_blocks():
    chk_blocks(WM)
    with pytest.raises(SystemExit):
        WM.blocks(125)          # блоков нет


def test_honest_optimum_independent():
    chk_optimum(WM)


def test_honest_gamma0_bitwise():
    chk_gamma0(WM)


def test_honest_constants_and_one_block_equals_drr():
    chk_constants(WM)
    X, U = H.world_xu(900, 0.10, 86024)
    th0 = QM.fit_point(X, U, np.r_[0.0, H.LAM])
    th1 = WM.fit(X, U, G5, np.zeros(900, int))[0]
    assert np.max(np.abs(th1 - th0)) <= 1e-10, "один блок при γ = 0,5 ≠ γ = 0"
    assert np.max(np.abs(WM.fit(X, U, 1e-7)[0] - th0)) <= 1e-5, "разрыв при γ → 0"


def test_objective_matches_own_record():
    for X, U in worlds():
        lab = H.my_labels(len(U))
        for th in (np.array([0.0, 0.0]), np.array([0.3, 0.2]), np.array([-0.1, -0.4])):
            assert abs(WM.objective(th, X, U, G5, lab) - H.jobj(th, X, U, lab, G5)[0]) <= 1e-13, "J ≠ своей записи"


def test_penalty_only_on_slope_not_on_intercept():
    X, U = H.world_xu(900, 0.10, 86025)
    lab = np.zeros(900, int)
    d = WM.objective(np.array([0.4, 0.0]), X, U, 0.5, lab) - WM.objective(np.array([0.0, 0.0]), X, U, 0.5, lab)
    f0 = lambda t: float(np.mean(U * np.exp(-(X @ t)) + X @ t - U))  # noqa: E731
    assert abs(d - (f0(np.array([0.4, 0.0])) - f0(np.zeros(2)))) <= 1e-14, "штраф на свободном члене"


# ---------------------------------------------------------------- мутанты
BL_OLD = "    lab, rest = np.zeros(n, int), n - K * size\n    for k in range(1, K):\n        lab[rest + k * size: rest + (k + 1) * size] = k\n    return lab"


def test_mutant_2_blocks_from_start_caught(tmp_path):
    M = H.mutant(tmp_path, HOST, [(BL_OLD, "    return np.minimum(np.arange(n) // size, K - 1)")])
    assert H.is_caught(chk_blocks, M), "блоки от начала (остаток к последнему) не пойманы"


def test_mutant_3_small_remainder_block_caught(tmp_path):
    M = H.mutant(tmp_path, HOST, [(BL_OLD, "    lab = (n - 1 - np.arange(n)) // size\n    return lab.max() - lab")])
    assert H.is_caught(chk_blocks, M), "малый неполный старший блок не пойман"


def test_mutant_1_max_without_ubar_caught(tmp_path):
    M = H.mutant(tmp_path, HOST, [("G = np.add.reduceat(q + h - U, st) / nb", "G = np.add.reduceat(q + h, st) / nb")])
    assert H.is_caught(chk_optimum, M), "max_b от mean ℓ без вычитания Ū_b не пойман независимой проверкой"


def test_mutant_4_soft_max_caught():
    """Мягкий максимум η = 20 вместо точного: оптимум ≠ оптимуму честной цели (внешний подменённый решатель, проверка — своя запись)."""
    def fit_soft(X, U, gamma, lab=None, lam=H.LAM):
        def J(t):
            G = np.array([H.jobj(t, X, U, lab, 0.0)[1][k] for k in range(int(lab.max()) + 1)])
            return (1 - gamma) * float(np.mean(U * np.exp(-(X @ t)) + X @ t - U)) + gamma * (np.log(np.sum(np.exp(20.0 * (G - G.max())))) / 20.0 + G.max()) + lam * t[1] ** 2
        return minimize(J, np.zeros(2), method="Nelder-Mead", options=dict(xatol=1e-12, fatol=1e-15, maxiter=4000)).x, dict(path="soft")

    class Soft:
        fit = staticmethod(fit_soft)
    assert H.is_caught(chk_optimum, Soft), "мягкий максимум η = 20 не пойман"


def test_mutant_5_gamma_not_half_caught(tmp_path):
    for g in ("0.4", "0.0", "1.0"):
        M = H.mutant(tmp_path, HOST, [("GAMMA, LAM_L, BLOCK, SEED_SELF = 0.5,", "GAMMA, LAM_L, BLOCK, SEED_SELF = %s," % g)], tag="g" + g.replace(".", ""))
        assert H.is_caught(chk_constants, M), "γ = %s не поймана" % g


def test_mutant_max_replaced_by_mean_caught(tmp_path):
    """max_b заменён средним по блокам: в цели (objective) и в решателе (fit возвращает решение γ = 0 при γ > 0)."""
    M = H.mutant(tmp_path, HOST, [("gamma * G.max() + lam", "gamma * float((nb @ G) / nb.sum()) + lam")])
    assert H.is_caught(test_objective_matches_own_record_of, M), "J со средним вместо max не поймана своей записью"
    M2 = H.mutant(tmp_path, HOST, [("    if gamma == 0.0:\n        return QM.fit_point(X, U, lv), ", "    if True:\n        return QM.fit_point(X, U, lv), ")], tag="all0")
    assert H.is_caught(chk_optimum, M2), "решатель без max (γ > 0 ≡ γ = 0) не пойман независимым оптимумом"


def test_objective_matches_own_record_of(M=WM):
    for X, U in worlds():
        lab = H.my_labels(len(U))
        for th in (np.array([0.0, 0.0]), np.array([0.3, 0.2]), np.array([-0.1, -0.4])):
            assert abs(M.objective(th, X, U, G5, lab) - H.jobj(th, X, U, lab, G5)[0]) <= 1e-13, "J ≠ своей записи"


def test_mutant_6_gamma0_through_general_solver_caught(tmp_path):
    M = H.mutant(tmp_path, HOST, [("    if gamma == 0.0:\n        return QM.fit_point(X, U, lv), ", "    if False:\n        return QM.fit_point(X, U, lv), ")])
    assert H.is_caught(chk_gamma0, M), "γ = 0 через общий решатель не поймано (ожидается ≠ побитно или отказ)"


def test_mutant_10_origin_without_check_caught(tmp_path):
    """θ = 0 принимается без проверки невязки; сильный эффект: настоящий оптимум θ̂₁ ≠ 0."""
    old = ("    if o is not None:\n        return np.zeros(X.shape[1]), dict(path=\"origin\", K=int(lab[-1]) + 1, amax=-1, nact=int(np.sum(o[0] > 0)), it=0, stat=o[1], maxG=0.0)")
    new = ("    if True:\n        return np.zeros(X.shape[1]), dict(path=\"origin\", K=int(lab[-1]) + 1, amax=-1, nact=0, it=0, stat=0.0, maxG=0.0)")
    M = H.mutant(tmp_path, HOST, [(old, new)])
    assert H.is_caught(chk_optimum, M), "θ = 0 без проверки не пойман"


def test_mutant_10b_linprog_ignores_sum_gamma_caught(tmp_path):
    """Честный код на мире «противоположные блоки» проходит (оптимум θ̂₀ ≠ 0); мутант без Σ y = γ принимает θ = 0."""
    chk_optimum_opposite(WM)
    pairs = [("A_eq=np.vstack([gG.T, np.ones(K)]), b_eq=np.r_[-(1.0 - gamma) * (w @ gG), gamma]", "A_eq=gG.T, b_eq=-(1.0 - gamma) * (w @ gG)"),
             ("max(float(np.max(np.abs((1.0 - gamma) * (w @ gG) + gG.T @ y))), abs(float(y.sum()) - gamma))", "float(np.max(np.abs((1.0 - gamma) * (w @ gG) + gG.T @ y)))")]
    M = H.mutant(tmp_path, HOST, pairs)
    assert H.is_caught(chk_optimum_opposite, M), "linprog без Σ y = γ не пойман"


def test_mutant_11_polish_without_certificate_and_loose_tolerance_caught(tmp_path):
    """Решатель останавливается вне оптимума: допуски ИП ослаблены, полировка принимается без сертификата и без шагов."""
    pairs = [("TOL_DUAL, TOL_GAP, TOL_POL, TOL_CERT, TOL_IP, MAXIT = 1e-11, 1e-12, 1e-13, 1e-12, 1e-9, 200", "TOL_DUAL, TOL_GAP, TOL_POL, TOL_CERT, TOL_IP, MAXIT = 1e-2, 1e-2, 1e-13, 1e-12, 1e-9, 200"),
             ("    for _ in range(50):\n        G, gG, HG, nb = parts(th, X, U, lab)", "    for _ in range(0):\n        G, gG, HG, nb = parts(th, X, U, lab)"),
             ("    return (th, s, A, yA, float(st)) if ok else None", "    return (th, s, A, yA, float(st))")]
    M = H.mutant(tmp_path, HOST, pairs)
    assert H.is_caught(chk_optimum, M), "несошедшийся решатель без сертификата не пойман"


def test_mutant_penalty_on_intercept_caught(tmp_path):
    M = H.mutant(tmp_path, HOST, [("    return np.r_[0.0, np.full(p - 1, lam)]", "    return np.full(p, lam)")])
    assert H.is_caught(chk_optimum, M) or H.is_caught(chk_gamma0, M), "штраф на свободном члене не пойман"


def test_mutant_kkt_certificate_removed_caught(tmp_path):
    """Сертификат ККТ: порог невязки ip-пути ослаблен до 1 — решатель обязан отказывать, мутант возвращает точку без сертификата; проверка — независимая стационарность."""
    pairs = [("TOL_DUAL, TOL_GAP, TOL_POL, TOL_CERT, TOL_IP, MAXIT = 1e-11, 1e-12, 1e-13, 1e-12, 1e-9, 200", "TOL_DUAL, TOL_GAP, TOL_POL, TOL_CERT, TOL_IP, MAXIT = 1e-11, 1e-12, 1e-13, 1e-12, 1.0, 3"),
             ("    return (th, s, A, yA, float(st)) if ok else None", "    return None")]
    M = H.mutant(tmp_path, HOST, pairs)
    assert H.is_caught(chk_optimum, M), "ip-путь без сертификата (допуск 1, 3 итерации) не пойман"
