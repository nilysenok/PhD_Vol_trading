"""AB, Т-Б (не автор): неподвижная точка A-FP (CARD разд. 7–8; № 187, 198) на всех шести мирах. Путь выпуска — `dab_rule.build` (одна реализация w0, ≈ 25 с) и дешёвый эквивалент без оценки
(`cheap_P`: метки `drg_rule.labels(Y)`, RG^syn = F(0, 0) = `dab_core.path`; совпадение с `build` проверено). A-FP: метки пути = ℓ, RG^syn = RG^gen, F(a*, b*) (`dab_core.path`) = μ побитно.
Мутанты: истина только на S; мир над архивным RG-e; μ из архивных F; метка строки i + 1 — ловятся A-FP; форма `dab_core` (столбцы z1 не те; нормировка от (0, 0)) ловится A-FP при честном генераторе;
генератор, зовущий `dab_core`, слеп для A-FP (тест фиксирует № 196) и ловится сканером `dab_syn_pre.k_scan`. Реальная колонка rv не читается."""
from __future__ import annotations

import ast

import numpy as np
import pytest

import s18_dab_helpers as H
import s18_dab_syn_helpers as S
import test_s18_dab_syn_world as TW
from models_v2.s18 import dab_core as C
from models_v2.s18 import dab_syn as SY
from models_v2.s18 import dab_syn_pre as PR

guard = S.guard
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def fp_of(M, kind: str) -> dict:
    D, (a, b, c) = S.frame(), S.KINDS[kind]
    Y, mu, g = M.world(D, kind, S.SEEDS[kind])
    return M.fixed_point(D, g, S.cheap_P(D, Y), a, b, c)


def test_fixed_point_all_six_worlds_and_independent_recount():
    D = S.frame()
    for kind, (a, b, c) in S.KINDS.items():
        Y, mu, g = S.world(kind)
        P = S.cheap_P(D, Y)
        assert all(fp_of(SY, kind).values()), kind
        assert np.array_equal(P["top"], g["lab"]) and np.array_equal(P["RG"], g["RG"]), "%s: метки пути ≠ ℓ или RG^syn ≠ RG^gen" % kind
        if not c:
            Ms2 = [dict(mo, act=mo["W"] is not None) for mo in D["Ms"]]
            F = C.path(Ms2, P["top"], {mo["k"]: (a, b) for mo in Ms2 if mo["act"]})["F"]
            assert np.array_equal(F, mu), "%s: F(a*, b*) пути ≠ μ побитно" % kind
        else:
            assert np.array_equal(np.where(D["inf"], P["RG"] * np.exp(c), P["RG"]), mu)


def test_build_path_equals_cheap_path_and_a_fp_on_w0_realization():
    """`dab_syn.path` (build, один вызов) = дешёвый путь: метки, RG^syn; реализация w0 — A-FP, A-RG, A-F, |S|."""
    rec, keep = S.evaluated("w0", S.SEEDS["ev0"])
    cheap = S.cheap_P(S.frame(), keep["Y"])
    assert np.array_equal(keep["P"]["top"], cheap["top"]) and np.array_equal(keep["P"]["RG"], cheap["RG"])
    assert all(rec["fp"].values()) and rec["fin"] and rec["rg"] == [] and rec["n_S"] == S.N_S
    assert rec["q_mu"] > 0 and all(np.isfinite(v) for v in rec["q"].values())
    assert np.array_equal(keep["mu"], keep["g"]["RG"]), "W0: μ = RG^gen"


def scen_fp_kinds(M) -> None:
    for kind in ("wab", "wa", "wb"):
        assert all(fp_of(M, kind).values()), "A-FP %s: %s" % (kind, [k for k, v in fp_of(M, kind).items() if not v])


@pytest.mark.parametrize("tag", ["truth_on_S_only", "label_archive_rge", "mu_archive_f", "label_next_row"])
def test_a_fp_catches_generator_truth_mutants(tag):
    """Подмена истины (только S; архивный RG-e; архивные F; метка строки i + 1) нарушает неподвижную точку."""
    S.caught(scen_fp_kinds, TW.mut_pairs()[tag], "fp_" + tag)


def test_mu_archive_f_is_equivalent_in_w0_documented():
    """Эквивалентность: в W0 (a* = b* = 0) архивные F W9 / DRe = F(0, 0) побитно — мутант «μ из архивных F» неотличим; поэтому обязателен мир W-ab (тест выше)."""
    M = H.mutant(TW.mut_pairs()["mu_archive_f"], "fp_equiv_w0", "dab_syn")
    assert all(fp_of(M, "w0").values())


def scen_form(core) -> None:
    """Честный генератор (`dab_syn`), путь — модуль `core` (подменный `dab_core`): F(a*, b*) = μ на мирах W-ab, W-a, W-b."""
    M = H.mutant([], "fp_core_copy", "dab_syn")
    M.C = core
    for kind in ("wab", "wa", "wb"):
        assert all(fp_of(M, kind).values()), "A-FP %s при форме ядра" % kind


@pytest.mark.parametrize("tag, pairs", [
    ("z1_columns_not_those", [("Z1 = [1, 4]", "Z1 = [2, 5]")]),
    ("normalization_at_zero", [('out[w["okR"]] = SM.final(hT, hR)[0]', 'out[w["okR"]] = SM.final(w["QT"] @ w["th"], hR)[0]')]),
    ("only_linear_p1", [("Z1 = [1, 4]", "Z1 = [1]")]),
])
def test_a_fp_catches_core_form_mutants_with_honest_generator(tag, pairs):
    H.check_caught(scen_form, pairs, "fp_core_" + tag)


GEN_CALLS_CORE = [("        lw[s] = o\n", "        lw[s] = C.ln_w(mo, a)[0]\n"), ("        lm[s] = o\n", "        lm[s] = C.ln_m(mo, b)[0]\n")]


def test_generator_calling_core_is_blind_for_a_fp_but_caught_by_scan_n196():
    """№ 196: генератор на коде `dab_core` разделяет ошибку формы с путём — A-FP слепа (честно фиксируем); ловит сканер `k_scan` (генератор не зовёт C / DR / GR)."""
    core = H.mutant([("Z1 = [1, 4]", "Z1 = [2, 5]")], "fp_blind_core")
    M = H.mutant(GEN_CALLS_CORE, "fp_blind_gen", "dab_syn")
    M.C = core
    assert all(fp_of(M, "wab").values()), "A-FP на слепом генераторе проходит — слепота подтверждена"
    assert PR.k_scan() == [], "честный код: сканер чист"
    orig = PR._tree
    try:
        PR._tree = lambda name: ast.parse(open(M.__file__, encoding="utf-8").read()) if name == "dab_syn.py" else orig(name)
        bad = PR.k_scan()
    finally:
        PR._tree = orig
    assert bad and any("слепота" in x or "№ 196" in x for x in bad), bad


def scan_of(M) -> list:
    orig = PR._tree
    try:
        PR._tree = lambda name: ast.parse(open(M.__file__, encoding="utf-8").read()) if name == "dab_syn.py" else orig(name)
        return PR.k_scan()
    finally:
        PR._tree = orig


@pytest.mark.parametrize("tag, pairs, needle", [
    ("gen_calls_drg_rule_labels", [('lab[i] = RS._lab_i(D["d"], D["tp"], Y, i)', 'lab[i] = GR.labels(D["d"], D["tp"], np.nan_to_num(Y, nan=1.0))["top"][i]')], "№ 196"),
    ("truth_reads_archive_files", TW.mut_pairs()["mu_archive_f"], "чтение файла"),
    ("labels_from_archive_rge", TW.mut_pairs()["label_archive_rge"], "чтение файла"),
])
def test_scan_catches_generator_calling_rule_or_reading_archive(tag, pairs, needle):
    """Сканер `k_scan`: генератор не зовёт `drg_rule` (метка из правила) и не читает архивные ряды (W9-U1n, W15-DRe, RG-e) — иначе № 196 / № 198."""
    bad = scan_of(H.mutant(pairs, "scan_" + tag, "dab_syn"))
    assert any(needle in x for x in bad), bad
