"""AC-DX-T, тестировщик (Ж-271 п. 2): правило выбора λ на известном ответе с ЗАДАННЫХ ПОТЕРЯХ.
G считает боевая `r_walk.choose` (подменены только обучение/прогноз/потеря: подгонка возвращает λ-метку, потеря блока — заданное число L[λ][b]);
затем `al_rule.decide_al` (новая) и `r_walk.decide` (старая, она же λ* из `choose`).
Вывод: «правило λ выбирает лучший вариант» = среди ничьей по w берётся λ с наименьшей средней валидационной QLIKE (наименьший Ḡ).
Мутанты (argmax Ḡ, знак G перевёрнут, меньший λ при равенстве) обязаны ронять `check_all`. Подмены возвращаются (классы № 43/52/110, 185). Ничего не пишется."""
import numpy as np
import pytest

import test_s18_al_h as H

LAMS = H.LAMS            # (0.1, 0.01, 0.001)
NTR, VAL = 252, 126
N = NTR + 3 * VAL
BASE = [0.5, 0.5, 0.5]

# L[λ][b] = mean_{V_b} ℓ(F(θ̂_λ)); база ℓ(F(0)) по блокам = BASE (числа двоично-точные там, где нужно точное равенство Ḡ)
CASES = {
    # (а) ничья по w (0,1 и 0,01: w = 3), λ = 0,001 — w = 2 вне ничьей, хотя средний выигрыш у неё не мал; лучшая валидационная QLIKE среди T — у 0,01
    "a_tie": dict(L={0.1: [0.49, 0.48, 0.47], 0.01: [0.45, 0.44, 0.46], 0.001: [0.40, 0.40, 0.53]}, base=BASE, new=0.01, old=0.1, w=(3, 3, 2)),
    # (б) нет ничьей: w = (3, 2, 0); лучшая средняя QLIKE у 0,01, но решает w -> 0,1; новая = старая
    "b_no_tie": dict(L={0.1: [0.49, 0.49, 0.49], 0.01: [0.30, 0.30, 0.60], 0.001: [0.6, 0.6, 0.6]}, base=BASE, new=0.1, old=0.1, w=(3, 2, 0)),
    # (в) нет допущенных (w ≤ 1 у всех): θ = 0
    "c_none": dict(L={0.1: [0.4, 0.6, 0.6], 0.01: [0.6, 0.4, 0.6], 0.001: [0.6, 0.6, 0.4]}, base=BASE, new=0.0, old=0.0, w=(1, 1, 1)),
    # (г) точное равенство Ḡ между 0,1 и 0,01 (двоично-точные числа, суммы равны): больший λ
    "d_equal": dict(L={0.1: [0.25, 0.375, 0.4375], 0.01: [0.375, 0.25, 0.4375], 0.001: [0.5625, 0.5625, 0.5625]}, base=BASE, new=0.1, old=0.1, w=(3, 3, 0)),
}


class Ctx:
    """Минимальный контекст для `choose`: уровни — позиции; потеря блока зашита в подмену `ell`."""
    arch = "CK"

    def __init__(self, base):
        self.x0_train = np.ones(N)
        self.rv = np.ones(N)
        self.lnf0 = np.zeros(N)
        for b in range(3):
            self.lnf0[NTR + b * VAL: NTR + (b + 1) * VAL] = base[b]

    def view_train(self, T):
        return ("T", len(T))

    def view(self, V):
        return ("V", np.asarray(V))

    def corr(self, T):
        return True


def g_from_losses(L, base, mp):
    """G боевой `r_walk.choose` при заданных потерях блоков; возвращает (λ_старое, w, G)."""
    from models_v2.s18 import r_loss as RL, r_walk as RW
    import torch

    def fit_r(VT, arch, lam, c, m, mode, corr=True, **kw):
        return [lam]

    def predict_lnc(th, VV, arch, corr=True):
        b = (int(VV[1][0]) - NTR) // VAL
        return np.full(len(VV[1]), L[th[0]][b])

    mp.setattr(RL, "fit_r", fit_r)
    mp.setattr(RL, "predict_lnc", predict_lnc)
    mp.setattr(RL, "ln_f", lambda lnc, V: lnc)
    mp.setattr(RL, "ell", lambda rv, lnf: np.asarray(lnf, float))     # потеря блока = заданное число
    return RW.choose(Ctx(base), np.arange(N), "R", "blocks")


def check_case(name, decide, mp, flip=False):
    from models_v2.s18 import r_walk as RW
    c = CASES[name]
    lam_o, w, G = g_from_losses(c["L"], c["base"], mp)
    # G совпал с независимым вычислением L − base, знак: G < 0 — улучшение
    for lam in LAMS:
        assert G[lam] == pytest.approx([c["L"][lam][b] - c["base"][b] for b in range(3)], abs=1e-12)
    assert tuple(w[k] for k in LAMS) == c["w"]
    assert lam_o == c["old"] == RW.decide(G, "blocks")[0]
    Gx = {lam: [-g for g in G[lam]] for lam in LAMS} if flip else G
    lam_n, _ = decide(Gx, "gbar")
    assert lam_n == c["new"], (name, lam_n, c["new"])
    # независимо: среди T (w = max, w ≥ 2) — наименьшая средняя валидационная QLIKE, равенство — больший λ
    if c["new"] > 0 and name in ("a_tie", "d_equal"):
        T = [lam for lam in LAMS if c["w"][LAMS.index(lam)] == max(c["w"])]
        mean = {lam: sum(c["L"][lam]) / 3 for lam in T}
        assert lam_n == max(lam for lam in T if mean[lam] == min(mean.values()))


def check_all(decide, mp, flip=False):
    for name in CASES:
        check_case(name, decide, mp, flip)


@pytest.fixture
def mp():
    m = pytest.MonkeyPatch()
    yield m
    m.undo()


def test_honest_rule_picks_lowest_validation_qlike_in_tie(mp):
    check_all(H.real("rule").decide_al, mp)


def test_tie_case_new_differs_from_old_and_is_the_best(mp):
    lam_o, w, G = g_from_losses(CASES["a_tie"]["L"], BASE, mp)
    A = H.real("rule")
    assert A.tied(G) and lam_o == 0.1 and A.decide_al(G, "gbar")[0] == 0.01 and A.decide_al(G, "large")[0] == 0.1
    gbar = {lam: sum(G[lam]) / 3 for lam in LAMS}
    assert gbar[0.01] < gbar[0.1] < 0 and A.decide_al(G, "gbar")[0] == min((l for l in (0.1, 0.01)), key=lambda l: gbar[l])


def test_no_tie_and_none_admitted_do_not_tie(mp):
    A = H.real("rule")
    assert not A.tied(g_from_losses(CASES["b_no_tie"]["L"], BASE, mp)[2])
    mp.undo()
    assert not A.tied(g_from_losses(CASES["c_none"]["L"], BASE, mp)[2])


def test_mutation_argmax_gbar_caught(tmp_path, mp):
    with H.mutant("rule", [("best = min(gbar.values())", "best = max(gbar.values())", 1)], tmp_path) as M:
        with pytest.raises(AssertionError):
            check_all(M.decide_al, mp)


def test_mutation_sign_of_g_flipped_caught(mp):
    check_all(H.real("rule").decide_al, mp)       # честный путь проходит
    mp.undo()
    with pytest.raises(AssertionError):
        check_all(H.real("rule").decide_al, mp, flip=True)


def test_mutation_equal_gbar_to_smaller_lambda_caught(tmp_path, mp):
    ed = [("return max(lam for lam in T if gbar[lam] == best), w", "return min(lam for lam in T if gbar[lam] == best), w", 1)]
    with H.mutant("rule", ed, tmp_path) as M:
        with pytest.raises(AssertionError):
            check_all(M.decide_al, mp)


def test_mutation_gbar_from_loss_instead_of_g_is_equivalent_not_a_mutant(mp):
    """Контроль силы: Ḡ и среднее L различаются на общую для блока константу base, поэтому порядок один и тот же — ловить нечего; проверка, что тест эту эквивалентность видит."""
    for name in ("a_tie", "d_equal"):
        c = CASES[name]
        _, _, G = g_from_losses(c["L"], c["base"], mp)
        mp.undo()
        gb = {lam: sum(G[lam]) / 3 for lam in LAMS}
        ml = {lam: sum(c["L"][lam]) / 3 for lam in LAMS}
        assert sorted(LAMS, key=lambda l: (gb[l], -l)) == sorted(LAMS, key=lambda l: (ml[l], -l))
