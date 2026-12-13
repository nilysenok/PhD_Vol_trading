"""W15-LB, тестировщик: синтетика допуска `wlb_syn` — известный ответ мира хвоста (E[Y/W9 | z] = оракул), p(z) на отрезке, κ = −2, умолчания читаются в момент вызова (№ 204 в), и мутанты (копии).
Seeds 85610…85689 (малые миры); реальная RV не читается (кадр `wlb_walk.syn_frame`, rv = NaN)."""
from __future__ import annotations

import numpy as np
import pytest

import s18_wlb_helpers as H
from models_v2.s18 import wlb_syn as SY0

guard = H.guard
CAUGHT = H.CAUGHT + (ValueError, IndexError, KeyError)
SEEDS = range(85610, 85690)


def a_jump_p(S, tmp):
    p = np.linspace(0.0, S.p_max(), 50)
    assert abs(float(S.jump(np.array(0.0)))) < 1e-15 and float(S.jump(p).max()) == pytest.approx(float(S.jump(S.p_max())), abs=1e-12), "j(0) = 0 и максимум в p_max"
    k = -2.0
    pb = np.array([0.0, 0.1, 0.3])
    exact = np.log((1 - pb) * np.exp(-k * pb) + pb * np.exp(k - k * pb))        # ln E e^{κ(B − p)}, Бернулли — перебор двух исходов
    assert np.max(np.abs(S.jump(pb, k) - exact)) < 1e-12, "j(p) ≠ ln E e^{κ(B − p)} (известный ответ)"
    js = np.linspace(0.0, float(S.jump(S.p_max())), 7)
    assert np.max(np.abs(S.jump(S.p_of(js)) - js)) < 1e-10, "p_of не обращает j"
    H.expect_refuse(lambda: S.p_of(np.array([float(S.jump(S.p_max())) + 1e-3])), "цель j* выше максимума j")
    H.expect_refuse(lambda: S.p_of(np.array([-1e-3])), "цель j* < 0")


def a_kappa(S, tmp):
    assert S.KAPPA == -2.0, "κ ≠ −2 (скачки вниз, CARD разд. 12)"
    D = H.frame()
    ok = ~D["mask_lb"]
    p = S.p_of(S.jstar({**D, "mask": D["mask_lb"]})[ok]) if "mask" not in D else S.p_of(S.jstar(D)[ok])
    assert 0.015 <= float(p.min()) and float(p.max()) <= 0.50, "p(z) вне ожидаемого отрезка [0,018; 0,47]: [%.3f; %.3f]" % (p.min(), p.max())


def a_defaults_late(S, tmp):
    """Умолчание κ читается в момент вызова: подмена `S.KAPPA` меняет j, p_max, p_of и мир `eff` (№ 204 в)."""
    old = S.KAPPA
    S.KAPPA = 2.0
    try:
        assert S.jump(np.array(0.1)) == S.jump(np.array(0.1), 2.0), "jump: умолчание κ связано при определении"
        assert S.p_max() == S.p_max(2.0), "p_max: умолчание связано при определении"
        js = np.array([0.05, 0.2])
        assert np.array_equal(S.p_of(js), S.p_of(js, 2.0)), "p_of: умолчание связано при определении"
    finally:
        S.KAPPA = old


def a_oracle_stat(S, tmp):
    """Известный ответ: E[Y/W9 | z] = e^{g_eff} — среднее по 80 seeds в крайних децилях j* и общий уровень на ok-строках (логнормальная оценка дала бы завышение)."""
    D = H.frame()
    ok = ~D["mask_lb"]
    Dm = D if "mask" in D else {**D, "mask": D["mask_lb"]}
    j = S.jstar(Dm)
    g = S.g_eff(Dm)
    ratio = np.mean([S.eff(Dm, s) / D["F0"] for s in SEEDS], axis=0)
    lo, hi = np.quantile(j[ok], 0.1), np.quantile(j[ok], 0.9)
    for name, sel in (("нижний дециль", ok & (j <= lo)), ("верхний дециль", ok & (j >= hi)), ("все ok", ok)):
        rel = float(np.mean(ratio[sel]) / np.mean(np.exp(g[sel])))
        assert abs(rel - 1.0) < 0.04, "E[Y/W9 | z] ≠ оракул на группе «%s»: отношение %.3f" % (name, rel)
    assert float(np.max(np.abs(g[~ok]))) == 0.0, "в маске g ≠ 0"
    s = 85615                                        # точное воспроизведение генератора (независимо от eff): ε = c₀ + σξ + κ(B − p) на ok, −σ²/2 + σξ в маске
    rng = np.random.default_rng(s)
    xi, u = rng.standard_normal(len(j)), rng.random(len(j))
    p = np.where(ok, S.p_of(j), 0.0)
    c0 = -0.5 * S.SG ** 2 - float(np.log(np.mean(np.exp(j[ok]))))
    want = np.where(ok, c0 + S.SG * xi + S.KAPPA * ((u < p) - p), -0.5 * S.SG ** 2 + S.SG * xi)
    assert float(np.max(np.abs(np.log(S.eff(Dm, s) / D["F0"]) - want))) < 1e-12, "ε генератора ≠ независимому воспроизведению (в том числе в маске)"


HONEST = [a_jump_p, a_kappa, a_defaults_late, a_oracle_stat]
_J = "def jump(p: np.ndarray, k: float | None = None)"
MUT = {
    "TS-m01_umolchanie_jump_svyazano": ([(_J, "def jump(p: np.ndarray, k: float = KAPPA)")], a_defaults_late),
    "TS-m02_umolchanie_p_max_svyazano": ([("def p_max(k: float | None = None)", "def p_max(k: float = KAPPA)")], a_defaults_late),
    "TS-m03_umolchanie_p_of_svyazano": ([("def p_of(js: np.ndarray, k: float | None = None)", "def p_of(js: np.ndarray, k: float = KAPPA)")], a_defaults_late),
    "TS-m04_kappa_plyus_2": ([("S0, SG, KAPPA, JMID, AMP, RCLIP = KS.S0, 0.5, -2.0,", "S0, SG, KAPPA, JMID, AMP, RCLIP = KS.S0, 0.5, 2.0,")], a_kappa),
    "TS-m05_orakul_zavyshen": ([("return np.where(ok, j - lm, 0.0)", "return np.where(ok, j - lm + 0.15, 0.0)")], a_oracle_stat),
    "TS-m06_uroven_bez_ln_mean": ([("c0 = -0.5 * SG ** 2 - float(np.log(np.mean(np.exp(j[ok]))))", "c0 = -0.5 * SG ** 2")], a_oracle_stat),
    "TS-m07_lognormalnaya_ocenka": ([("return np.where(ok, j - lm, 0.0)", "return np.where(ok, j - lm + 0.5 * KAPPA ** 2 * p_of(np.where(ok, j, 0.0)) * (1 - p_of(np.where(ok, j, 0.0))), 0.0)")], a_oracle_stat),
    "TS-m08_j_bez_nul": ([("return -k * p + np.log1p(p * np.expm1(k))", "return -k * p + np.log1p(p * np.expm1(k)) + 0.01")], a_jump_p),
    "TS-m09_p_of_bez_otkaza": ([('if (js < 0).any() or (js > float(jump(hi0, k))).any():', "if False:")], a_jump_p),
    "TS-m10_skachok_v_maske": ([("eps = np.where(ok, c0 + SG * xi + k * (B - p), -0.5 * SG ** 2 + SG * xi)", "eps = c0 + SG * xi + k * (B - p)")], a_oracle_stat),
}


@pytest.mark.parametrize("c", HONEST, ids=lambda f: f.__name__)
def test_honest_syn(tmp_path, c):
    c(SY0, tmp_path)


def test_control_copy_clean(tmp_path):
    S = H.mutant(tmp_path, "wlb_syn", [], "ctl")
    for c in HONEST:
        c(S, tmp_path)


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_syn_mutant_caught(tmp_path, k):
    pairs, check = MUT[k]
    S = H.mutant(tmp_path, "wlb_syn", pairs)
    with pytest.raises(CAUGHT):
        check(S, tmp_path)
