"""T1S3 (G2): каждая абляция убирает ровно один названный компонент; число параметров, идентификаторы, имена сочетаний, N не больше 100. Мутанты — правка исходного текста и повторное исполнение."""
from __future__ import annotations

import inspect
import textwrap

import pytest

from models_v2.gl3v.t1s3 import s3_spec as S

FINAL = set(S.FINAL_REGS)


def test_each_single_ablation_removes_exactly_one_named_component():
    for name, comp in S.REMOVE.items():
        sp = S.build((name,))
        assert set(sp.regs) == FINAL - {comp} and sp.het == "fe" and sp.k == 1, name
    bp = S.build(("Bp",))
    assert bp.regs == S.FINAL_REGS and bp.het == "pool"
    assert S.Spec().het == "fe" and S.Spec().regs == S.FINAL_REGS and "KL4" not in S.Spec().kls


def test_standalone_references_are_classical_har_j_and_s1_without_d():
    cj, dd = S.build(("Cj",)), S.build(("Dd",))
    assert cj.regs == ("d", "w", "m", "J0") and cj.het == "pool"
    assert dd.regs == ("w", "m") and dd.het == "pool"


def test_param_counts_known_answers():
    assert S.n_params(S.Spec(), "KL1") == 8 + 17 + 1 == 26  # точная версия (FIX)
    assert S.n_params(S.build(("Bp",)), "KL1") == 8 + 1 + 1
    assert S.n_params(S.build(("Cj",)), "KL1") == 4 + 1 + 1 == 6 and S.n_params(S.build(("Dd",)), "KL0") == 3
    assert S.n_params(S.build(("Aj0", "Aj1", "Aj2", "Aj3", "Aj4", "Bp")), "KL1") == 3 + 1 + 1 == 5  # сочетание «без скачков + общий» = S1
    assert S.n_components(S.Spec(), "KL1") == 8 + 1 + 1 and S.n_components(S.build(("Bp",)), "KL0") == 8


def test_combination_names_and_back_parsing():
    assert S.name_of(("Aj1", "Aj2", "Bp")) == "Z.Aj1Aj2Bp" and S.name_of(("Bp",)) == "Bp"
    assert S.comps_of("Z.Aj1Aj2Bp") == ["Aj1", "Aj2", "Bp"] and S.comps_of("Z.AdAwAm") == ["Ad", "Aw", "Am"] and S.comps_of("Cj") == ["Cj"]
    assert S.build(("Aj1", "Aj2", "Bp")).regs == ("d", "w", "m", "J0", "J3", "J4")


def test_apply_rejects_unknown_and_double_removal():
    with pytest.raises(ValueError):
        S.apply(S.Spec(), "X9")
    with pytest.raises(ValueError):
        S.apply(S.apply(S.Spec(), "Am"), "Am")


def test_ids_and_registration_bound():
    ids = S.ids_of("Aw", S.build(("Aw",)))
    assert ids[0] == "T1-S3-Aw.KL0" and len(ids) == 6 and ids[-1] == "T1-S3-Aw.KL6b" and not any("KL4" in i for i in ids)
    n_single = (len(S.SINGLES) + len(S.REFS)) * 6
    assert len(S.SINGLES) == 9 and len(S.REFS) == 2 and n_single == 66
    assert n_single + 3 * 6 + 8 <= S.POTOLOK_N  # единичные + Z ≤ 3 + full ≤ 8


def mutant_apply(old: str, new: str):
    src = textwrap.dedent(inspect.getsource(S.apply))
    assert old in src
    ns = {"replace": S.replace, "REMOVE": S.REMOVE}
    exec(src.replace(old, new, 1), ns)  # noqa: S102
    return ns["apply"]


def test_mutant_removes_wrong_component_is_caught():
    """Мутант «убирается не REMOVE[comp], а 'm'»: проверка единичной абляции его ловит."""
    bad = mutant_apply("r != REMOVE[comp]", "r != 'm'")
    sp = bad(S.Spec(), "Aw")
    assert set(sp.regs) != FINAL - {S.REMOVE["Aw"]}


def test_mutant_pool_keeps_fe_is_caught():
    bad = mutant_apply('het="pool"', 'het="fe"')
    assert bad(S.Spec(), "Bp").het != "pool"
