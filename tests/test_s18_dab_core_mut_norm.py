"""AB, Т-А1: обязательные мутанты CARD разд. 9 — группы «нормировка» и «форма» (копии `dab_core.py` в scratchpad `ta1/mut/`; на честном модуле сценарий проходит, на мутанте падает).
Нормировка: границы / m_T от (0, 0); общая нормировка после переключения (mean F/F_A := 1, mean F/RG := 1); s_j пересчитан с a (T по всей выборке — в `test_s18_dab_core_pit.py`).
Форма: z1-члены не те; θ̂ DRe зависит от a. Эквивалентные («(1 + b) только к θ̂₁», «свободный член в Z1») печатают «эквивалентен» и не засчитываются."""
from __future__ import annotations

import sys

import pytest
import s18_dab_helpers as H

from models_v2.s18 import dab_core as C

guard = H.guard
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

LW, LM = 'out[w["okR"]] = SM.final(hT, hR)[0]', 'out[d["okR"]] = SM.final(hT, hR)[0]'
W0, D0 = 'w["QT"] @ w["th"]', 'd["XT"] @ d["th"]'
FRET = "F=np.where(top, De, Wa), lnW=lw"
MIX = '(lambda G, R0: G * np.mean(R0[ctx["inf"]]) / np.mean(G[ctx["inf"]]))(np.where(top, De, Wa), np.where(top, ctx["FA"] * np.exp(_zero(Ms)[0] + _zero(Ms)[1]), ctx["FA"] * np.exp(_zero(Ms)[0])))'
Z1P = [("Z1 = [1, 4]", "Z1 = %s" % z) for z in ("[2, 5]", "[1]", "[4]", "[1, 2, 3, 4, 5, 6]")]

MUT = {
    # нормировка
    "norm_m_and_bounds_from_zero_w": ([(LW, 'out[w["okR"]] = SM.final(%s, hR)[0]' % W0)], H.scen_known),
    "norm_m_from_zero_w": ([(LW, 'out[w["okR"]] = np.clip(hR, hT.min(), hT.max()) - SM.lme(%s)' % W0)], H.scen_known),
    "norm_bounds_from_zero_w": ([(LW, 'out[w["okR"]] = np.clip(hR, (%s).min(), (%s).max()) - SM.lme(hT)' % (W0, W0))], H.scen_known),
    "norm_m_and_bounds_from_zero_d": ([(LM, 'out[d["okR"]] = SM.final(%s, hR)[0]' % D0)], H.scen_known),
    "norm_m_from_zero_d": ([(LM, 'out[d["okR"]] = np.clip(hR, hT.min(), hT.max()) - SM.lme(%s)' % D0)], H.scen_known),
    "norm_bounds_from_zero_d": ([(LM, 'out[d["okR"]] = np.clip(hR, (%s).min(), (%s).max()) - SM.lme(hT)' % (D0, D0))], H.scen_known),
    "norm_hand_m_from_zero_w": ([(LW, 'out[w["okR"]] = np.clip(hR, hT.min(), hT.max()) - SM.lme(%s)' % W0)], H.scen_hand),
    "norm_hand_bounds_from_zero_d": ([(LM, 'out[d["okR"]] = np.clip(hR, (%s).min(), (%s).max()) - SM.lme(hT)' % (D0, D0))], H.scen_hand),
    "common_norm_mean_f_over_fa_is_one": ([(FRET, 'F=(lambda G: G / np.mean(G[ctx["inf"]] / ctx["FA"][ctx["inf"]]))(np.where(top, De, Wa)), lnW=lw')], H.scen_known),
    "common_norm_mean_f_over_rg_is_one": ([(FRET, "F=%s, lnW=lw" % MIX)], H.scen_known),
    "sj_recomputed_with_a": ([('hT, hR = w["QT"] @ th, w["QR"] @ th', 'Qs = np.ones(7)\n    Qs[4] = 1.0 + a\n    hT, hR = (w["QT"] / Qs) @ th, (w["QR"] / Qs) @ th')], H.scen_known),
    # форма
    "z1_cols_2_5": ([Z1P[0]], H.scen_known),
    "z1_only_linear_p1": ([Z1P[1]], H.scen_known),
    "z1_only_quadratic_p4": ([Z1P[2]], H.scen_known),
    "z1_all_slopes": ([Z1P[3]], H.scen_known),
    "z1_hand_cols_2_5": ([Z1P[0]], H.scen_hand),
    "z1_hand_only_linear": ([Z1P[1]], H.scen_hand),
    "dre_theta_depends_on_a": ([("lw[s], lm[s] = ln_w(mo, a_)[0], ln_m(mo, b_)[0]", "lw[s], lm[s] = ln_w(mo, a_)[0], ln_m(mo, b_ + 0.1 * a_)[0]")], H.scen_known),
    "dre_row_r_not_scaled_by_b": ([(  # (1 + b) применён к T, но не к строкам R: hR от архивного θ̂
        'd["th"]\n    hT, hR = d["XT"] @ t, d["XR"] @ t', 'd["th"]\n    hT, hR = d["XT"] @ t, d["XR"] @ d["th"]')], H.scen_known),
}


@pytest.mark.parametrize("tag", sorted(MUT))
def test_mutant_caught(tag):
    pairs, scen = MUT[tag]
    H.check_caught(scen, pairs, tag)


@pytest.mark.parametrize("tag, pairs", [
    ("b_only_theta1", [('t = (1.0 + b) * d["th"]', 't = d["th"].astype(float).copy()\n    t[1] = (1.0 + b) * t[1]')]),
    ("z1_with_intercept", [("Z1 = [1, 4]", "Z1 = [0, 1, 4]")]),
    ("z_tilde_recomputed_with_scale", [('QT, QR = W.design(*M.std(Dw["Z"]["main"][T], Dw["Z"]["main"][R[okR]]), "scale")',
                                        'QT, QR = W.design(*M.std(1.5 * Dw["Z"]["main"][T], 1.5 * Dw["Z"]["main"][R[okR]]), "scale")')]),
])
def test_equivalent_mutants_are_printed_not_counted(tag, pairs, capsys):
    """θ̂₀ в M и свободный член в W сокращаются (N — инвариант к общему сдвигу h): мутант совпадает с честным кодом до 1e-12, тест не засчитывает его как пойманный."""
    m = H.mutant(pairs, tag)
    for scen in (H.scen_known, H.scen_hand, H.scen_grad):
        scen(m)
    print("эквивалентен: %s (сдвиг h на константу не меняет обрезку и нормировку)" % tag)
    with capsys.disabled():
        print("эквивалентен: %s — не засчитан как пойманный" % tag)
    assert "эквивалентен" in capsys.readouterr().out


def test_isolation_no_residue():
    assert not [k for k in sys.modules if k.startswith("ta1_")]
    assert C.Z1 == [1, 4] and C.MIN_POOL == 630
