"""AB, Т-Б (не автор): миры `dab_syn` на seeds 49900…49999 — генератор против НЕЗАВИСИМОЙ реализации теста (`ref_gen`: θ(a*) по номерам столбцов, clip по T, m_T, метка — searchsorted),
треугольность и PIT ξ (ξ_j при j ≥ m не меняет строки < m; метка строки i зависит от Y_{<i}), свойства миров (μ = F_A вне информативных; W0: μ = RG^syn; W-c; не архив), кадр (S 918, 1548).
Мутанты — копии `dab_syn` в scratchpad (`s18_dab_helpers.mutant`): ξ со сдвигом +1, метка строки i + 1, истина только на S (пары пула с истиной (0, 0)), мир над архивным RG-e, μ из архивных F W9 / DRe (№ 198).
Реальная колонка rv не читается; архивные ряды — только F, F_A, src."""
from __future__ import annotations

import numpy as np
import pytest

import s18_dab_helpers as H
import s18_dab_syn_helpers as S
from models_v2.s18 import dab_syn as SY

guard = S.guard
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
PIT_M = 1000
RG_E, W9_F, DRE_F = (str(H.REG / p) for p in ("DRE/RG/RG-e.parquet", "W9/X/W9-U1n.parquet", "W15/DR/W15-DRe.parquet"))
INJECT = '_feq, _C = DR._feq, {}\n_ARCH = __import__("pandas").read_parquet(r"%s", columns=["%s"])["%s"].to_numpy()\n'


def test_frame_facts():
    D = S.frame()
    assert D["n"] == S.N_D and int(D["S"].sum()) == S.N_S and int(D["inf"].sum()) == S.N_INF and D["rv_nan"] and D["tp_incr"]
    assert D["n_w"] == 75 and D["n_ab"] == 44 and str(D["first_w"])[:10] == "2020-08-03" and str(D["first_ab"])[:10] == "2023-04-03"
    assert np.array_equal(D["inf"], D["inf_core"]) and not (D["S"] & ~D["inf"]).any(), "S ⊂ информативные; информативные — по маскам W9 и DR"
    assert [str(x)[:10] for x in np.atleast_1d(D["mask_w"])] == ["2022-04-29"] and np.atleast_1d(D["mask_d"]).size == 0


def scen_ref(M) -> None:
    """Истина = независимая реализация на всех шести мирах (Y, μ, ℓ, RG^gen)."""
    D = S.frame()
    for kind, st in S.KINDS.items():
        xi = SY.xi_of(S.SEEDS[kind])
        g, r = M.gen(D, xi, *st), S.ref_gen(D, xi, *st)
        assert np.array_equal(g["lab"], r["lab"]), "%s: метки ℓ ≠ эталону" % kind
        for k in ("Y", "mu", "RG"):
            assert np.allclose(g[k], r[k], rtol=1e-12, atol=0.0), "%s: %s ≠ эталону" % (kind, k)


def test_generator_equals_independent_reference():
    scen_ref(SY)


def scen_pit(M) -> None:
    """Треугольность: ξ_j (j ≥ m) не меняет Y, μ, ℓ, RG строк < m побитно; меняет строки ≥ m; ξ_j (j < m) через метку влияет на следующие."""
    D, rng = S.frame(), np.random.default_rng(S.SEEDS["pit"])
    xi = SY.xi_of(S.SEEDS["pit"])
    xi2 = xi.copy()
    xi2[PIT_M:] = rng.standard_normal(len(xi) - PIT_M)
    g1, g2 = M.gen(D, xi, 0.75, 0.75, 0.0), M.gen(D, xi2, 0.75, 0.75, 0.0)
    for k in ("Y", "mu", "lab", "RG"):
        assert np.array_equal(g1[k][:PIT_M], g2[k][:PIT_M]), "ξ будущего изменил %s строк < %d" % (k, PIT_M)
    assert not np.array_equal(g1["Y"][PIT_M:], g2["Y"][PIT_M:]), "ξ_j (j ≥ m) не повлиял на Y_j"
    lo, hi = xi.copy(), xi.copy()
    lo[100], hi[100] = -8.0, 8.0                                  # метка строки 101 зависит от Y_100 (пара с t⁺ = d_101)
    gl, gh = M.gen(D, lo, 0.75, 0.75, 0.0), M.gen(D, hi, 0.75, 0.75, 0.0)
    assert (not gl["lab"][101]) and gh["lab"][101], "метка строки i не зависит от Y_{i−1} — генератор не треугольный"
    assert np.array_equal(gl["Y"][:100], gh["Y"][:100]) and np.array_equal(gl["lab"][:101], gh["lab"][:101])


def test_triangular_pit_of_xi():
    scen_pit(SY)


def scen_world(M) -> None:
    D = S.frame()
    for kind, (a, b, c) in S.KINDS.items():
        Y, mu, g = M.world(D, kind, S.SEEDS[kind])
        assert np.isfinite(Y).all() and (Y > 0).all() and np.isfinite(mu).all() and (mu > 0).all()
        assert np.allclose(Y / mu, np.exp(-0.5 * 0.5 ** 2 + 0.5 * SY.xi_of(S.SEEDS[kind])), rtol=1e-12, atol=0.0), "Y ≠ μ·exp(−σ²/2 + σξ)"
        assert np.array_equal(mu[~D["inf"]], D["FA"][~D["inf"]]), "вне информативных строк μ = F_A"
        assert 100 < int(g["lab"].sum()) < 1500
        if (a, b, c) == (0.0, 0.0, 0.0):
            assert np.array_equal(mu, g["RG"]), "W0: μ = RG^syn"
        if c:
            on = D["inf"]
            assert np.allclose(mu[on], g["RG"][on] * np.exp(c), rtol=1e-13, atol=0.0), "W-c: μ = RG·e^{c} на информативных"
    assert not np.allclose(M.world(D, "wab", S.SEEDS["wab"])[1], M.world(D, "w0", S.SEEDS["wab"])[1]), "миры W0 и W-ab не различаются"


def test_world_properties():
    scen_world(SY)


def scen_arch(M) -> None:
    """Мир не читает архив (№ 198): метки ℓ по синтетическому Y расходятся с метками RG-e по реальной RV; μ (a* = 0,75) ≠ F архивного W9 на информативных строках без метки."""
    D, A = S.frame(), H.archive()
    Y, mu, g = M.world(D, "wab", S.SEEDS["wab"])
    assert int((g["lab"] != A["top"]).sum()) > 100, "метки мира совпали с метками RG-e по реальной RV"
    inf = D["inf"] & ~g["lab"]
    assert int((np.abs(mu[inf] - A["W9"][inf]) > 1e-9).sum()) > 300, "μ совпала с архивным F W9"
    assert np.array_equal(M.world(D, "w0", S.SEEDS["w0"])[1][~D["inf"]], A["FA"][~D["inf"]])


def test_truth_is_not_archive():
    scen_arch(SY)


def mut_pairs() -> dict:
    return {
        "xi_shift_plus_one": [("Y[i] = mu[i] * noise[i]", "Y[i] = mu[i] * noise[min(i + 1, n - 1)]")],
        "label_next_row": [('lab[i] = RS._lab_i(D["d"], D["tp"], Y, i)', 'lab[i] = RS._lab_i(D["d"], D["tp"], Y, min(i + 1, n - 1))')],
        "truth_on_S_only": [('n, FA, inf = len(xi), D["FA"], D["inf"]', 'n, FA, inf = len(xi), D["FA"], D["S"]')],
        "label_archive_rge": [('lab[i] = RS._lab_i(D["d"], D["tp"], Y, i)', "lab[i] = _ARCH[i] == 'DRe'"), ("_feq, _C = DR._feq, {}\n", INJECT % (RG_E, "src", "src"))],
        "mu_archive_f": [("mu[i] = (De[i] if lab[i] else Wa[i]) if c == 0.0 else RG[i] * np.exp(c)", "mu[i] = (_AD[i] if lab[i] else _ARCH[i]) if c == 0.0 else RG[i] * np.exp(c)"),
                         ("_feq, _C = DR._feq, {}\n", INJECT % (W9_F, "F", "F") + '_AD = __import__("pandas").read_parquet(r"%s", columns=["F"])["F"].to_numpy()\n' % DRE_F)],
    }


@pytest.mark.parametrize("tag", ["xi_shift_plus_one", "label_next_row", "truth_on_S_only", "label_archive_rge", "mu_archive_f"])
def test_generator_mutants_caught_by_reference(tag):
    """Эталон теста ловит каждую подмену истины (форма генератора), включая мир над архивом."""
    S.caught(scen_ref, mut_pairs()[tag], "w_" + tag)


def test_pit_mutant_xi_shift_caught():
    S.caught(scen_pit, mut_pairs()["xi_shift_plus_one"], "w_pit_xi")


@pytest.mark.parametrize("tag", ["label_archive_rge", "mu_archive_f"])
def test_archive_mutants_caught_by_not_archive_property(tag):
    """Независимо от эталона: свойство «мир ≠ архив» ловит мир над архивным RG-e и μ из архивных F."""
    S.caught(scen_arch, mut_pairs()[tag], "w_arch_" + tag)
