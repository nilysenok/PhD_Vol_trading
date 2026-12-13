"""W10-Y, миры синтетики `wy_syn` (П2 «излом + линейные хвосты + насыщение», линейный): известный ответ (независимая пересборка), нормировка mean e^g = 1, свойство миров (R² проекций),
мутанты копии `wy_syn`. Реальная RV не используется (кадр `wy_walk.syn_frame`, rv = NaN); seeds 71701…71705, 71720."""
from __future__ import annotations

import numpy as np
import pytest

import test_s18_wy_ver as V
from models_v2.s18 import wk_syn as KS
from models_v2.s18 import wp_syn as PS
from models_v2.s18 import wy_syn as YS
from test_s18_wy_ver import CAUGHT, D0, mutant, my_ncs


def _r2(X, g):
    r = g - X @ np.linalg.lstsq(X, g, rcond=None)[0]
    return 1.0 - float(r @ r) / float(((g - g.mean()) ** 2).sum())


def a_g_form(ys):
    """g_form = Σ_j [a_j z̃_j + c_j |z̃_j|] − log mean exp(·) по строкам вне маски (своя пересборка ≤ 1e-12); mean e^g = 1; излом (c ≠ 0) в нуле генератора."""
    D = D0()
    z, ok = KS.zgen(D), ~D["mask"]
    g = sum(a * z[:, j] + c * np.abs(z[:, j]) for j, (a, c) in enumerate(((0.10, -0.10), (0.0, 0.08), (0.05, 0.05))))
    g = g - np.log(np.mean(np.exp(g[ok])))
    assert np.abs(ys.g_form(D) - g).max() <= 1e-12 and abs(np.mean(np.exp(ys.g_form(D)[ok])) - 1.0) <= 1e-12, "g_form ≠ пересборке / mean e^g ≠ 1"


def a_g_lin(ys):
    D = D0()
    z, ok = KS.zgen(D), ~D["mask"]
    g = 0.10 * z[:, 0] + 0.05 * z[:, 1]
    g = g - np.log(np.mean(np.exp(g[ok])))
    assert np.abs(ys.g_lin(D) - g).max() <= 1e-12 and abs(np.mean(np.exp(ys.g_lin(D)[ok])) - 1.0) <= 1e-12, "g_lin ≠ пересборке"


def a_world(ys):
    """RV_syn = F_A·exp(g − σ₀²/2 + σ₀ξ), ξ = default_rng(seed).standard_normal; оракул = F_A·e^g; среднее U при данном g — e^g (E[exp(σ₀ξ − σ₀²/2)] = 1)."""
    D, s = D0(), 71703
    xi = np.random.default_rng(s).standard_normal(len(D["F0"]))
    exp = D["F0"] * np.exp(ys.g_form(D) - 0.5 * PS.S0 ** 2 + PS.S0 * xi)
    assert np.allclose(ys.formw(D, s), exp, rtol=1e-12, atol=0), "formw ≠ F_A·exp(g − σ₀²/2 + σ₀ξ)"
    assert np.allclose(ys.oracle(D, ys.g_form(D)), D["F0"] * np.exp(ys.g_form(D)), rtol=1e-14, atol=0)
    z = ys.linw(D, s) / D["F0"] / np.exp(ys.g_lin(D))
    assert abs(np.mean(np.exp(PS.S0 * xi - 0.5 * PS.S0 ** 2)) - 1.0) < 0.02 and np.allclose(z, np.exp(PS.S0 * xi - 0.5 * PS.S0 ** 2), rtol=1e-12), "шум линейного мира не e^{σ₀ξ − σ₀²/2}"


def a_property(ys):
    """Свойство миров: П2 — R² на класс сплайна [1, z̃, N(z̃)] (узлы — квантили 10/50/90 генератора) выше, чем на [1, z̃, z̃²]; линейный мир — точен в обоих (≥ 1 − 1e-12)."""
    D = D0()
    ok, z = ~D["mask"], KS.zgen(D)
    z = z[ok]
    XQ = np.hstack([np.ones((len(z), 1)), z, z ** 2])
    XS = np.hstack([np.ones((len(z), 1)), z, np.column_stack([my_ncs(z[:, j], np.quantile(z[:, j], [0.1, 0.5, 0.9])) for j in range(3)])])
    g2 = ys.g_form(D)[ok]
    assert _r2(XS, g2) > _r2(XQ, g2) + 0.02, "П2: сплайн не лучше квадрата (%.4f vs %.4f)" % (_r2(XS, g2), _r2(XQ, g2))
    gl = ys.g_lin(D)[ok]
    assert _r2(XS, gl) >= 1 - 1e-12 and _r2(XQ, gl) >= 1 - 1e-12


CHECKS = (a_g_form, a_g_lin, a_world, a_property)
MUT = {
    "TY-s01_znak_izloma": [("G_FORM = ((0.10, -0.10), (0.0, 0.08), (0.05, 0.05))", "G_FORM = ((0.10, 0.10), (0.0, 0.08), (0.05, 0.05))")],
    "TY-s02_bez_normirovki": [("    return g - (c + float(np.log(np.mean(np.exp(g[ok] - c)))))", "    return g")],
    "TY-s03_shum_bez_popravki": [("D[\"F0\"] * np.exp(g - 0.5 * S.S0 ** 2 + S.S0 * xi)", "D[\"F0\"] * np.exp(g + S.S0 * xi)")],
    "TY-s04_normirovka_po_vsem_strokam": [("    ok = ~D[\"mask\"]\n    c = float", "    ok = np.ones_like(D[\"mask\"])\n    c = float")],
    "TY-s05_oracul_s_shumom": [("    return D[\"F0\"] * np.exp(g)", "    return D[\"F0\"] * np.exp(g) * 1.01")],
    "TY-s06_linejnyj_mir_s_kvadratom": [("return _norm(D, KS.zgen(D) @ np.asarray(G_LIN, float))", "return _norm(D, KS.zgen(D) @ np.asarray(G_LIN, float) + 0.05 * KS.zgen(D)[:, 0] ** 2)")],
}


def test_syn_honest():
    for c in CHECKS:
        c(YS)


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_syn_mutant_caught(tmp_path, k):
    ys = mutant(tmp_path, "wy_syn", MUT[k], "m")
    hit = []
    for c in CHECKS:
        try:
            c(ys)
        except CAUGHT as e:
            hit.append("%s: %s" % (c.__name__, str(e)[:60]))
    assert hit, "мутант %s не пойман" % k
