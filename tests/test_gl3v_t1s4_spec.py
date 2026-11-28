"""T1S4 (G2): спецификации кандидатов — каждый меняет ровно один названный компонент базы; имена и идентификаторы; сложность (43) известным ответом; sha кода и карточки."""
from __future__ import annotations

import pytest

from models_v2.gl3v.t1s4 import s4_spec as S


def test_bases_are_classic_harj_with_one_jump_and_known_param_counts():
    assert S.BASE[1].regs == S.BASE[5].regs == ("d", "w", "m", "J0")
    assert S.BASE[1].het == "pool" and S.BASE[5].het == "fe"
    assert S.n_params(S.BASE[1], "KL1") == 6 and S.n_params(S.BASE[5], "KL1") == 22  # 4 + 1 + 1; 4 + 17 + 1
    assert S.n_components(S.BASE[1], "KL1") == 5 and S.n_components(S.BASE[5], "KL1") == 6


@pytest.mark.parametrize("h", S.HS)
def test_each_candidate_changes_exactly_one_thing(h):
    base = S.BASE[h]
    for comp, field, val in (("C1", "kls", ("KL0",)), ("R1", "k", 2), ("R2", "k", 4), ("F1", "regs", ("d", "w", "J0")), ("P1", "het", "pool")):
        sp = S.build(h, (comp,))
        diff = [f for f in ("regs", "het", "k", "kls") if getattr(sp, f) != getattr(base, f)]
        if comp == "P1" and h == 1:
            assert diff == []  # на h1 база уже с общим членом: P1 не вызывается цепочкой (DIMS[1] без P)
        else:
            assert diff == [field] and getattr(sp, field) == val, (comp, diff)
    assert "P" not in S.DIMS[1] and S.DIMS[5][0] == "P"


def test_f1_requires_monthly_term_and_unknown_component_refused():
    with pytest.raises(ValueError):
        S.apply(S.build(1, ("F1",)), "F1")
    with pytest.raises(ValueError):
        S.apply(S.BASE[1], "Aj0")  # абляции S3 здесь не применяются


def test_every_candidate_keeps_a_jump_term_except_none():
    """HAR-J без скачка — не кандидат: ни одна комбинация цепочек не убирает J0."""
    for h in S.HS:
        for comps in [(), ("F1",), ("C1", "R1", "F1"), ("P1", "R2")]:
            if "P1" in comps and h == 1:
                continue
            assert S.has_jump(S.build(h, comps).regs)


def test_names_roundtrip_and_ids():
    for h in S.HS:
        assert S.comps_of(h, S.name_of(h, ())) == ()
        for comps in [("R1",), ("C1", "R1", "F1"), ("P1", "F1")]:
            assert S.comps_of(h, S.name_of(h, comps)) == comps
    assert S.name_of(1, ()) == "Cj" and S.name_of(5, ()) == "Cjfe" and S.name_of(5, ("P1", "R1")) == "Z.P1R1"
    assert S.ids_of("R1", S.build(1, ("R1",))) == ["T1-S4-R1.KL0", "T1-S4-R1.KL1", "T1-S4-R1.KL2", "T1-S4-R1.KL3", "T1-S4-R1.KL6", "T1-S4-R1.KL6b"]
    assert S.ids_of("C1", S.build(1, ("C1",))) == ["T1-S4-C1.KL0"]


def test_pair_budget_within_ceiling():
    """Верхняя оценка N карточки (разд. 5): dev h1 ≤ 37, dev h5 ≤ 49, full ≤ 14 — в сумме не выше потолка."""
    singles = {"C1": 1, "R1": 6, "R2": 6, "F1": 6, "P1": 6}
    n1 = sum(singles[c] for d in S.DIMS[1] for c in S.CHAIN[d]) + 6 * (len(S.DIMS[1]) - 1)  # одиночные + попытки сочетания (длины 3, 2)
    n5 = 6 + sum(singles[c] for d in S.DIMS[5] for c in S.CHAIN[d]) + 6 * (len(S.DIMS[5]) - 1)  # база + одиночные + попытки (длины 4, 3, 2)
    assert (n1, n5) == (31, 49) and n1 <= 37 and n5 <= 49 and 37 + 49 + 14 <= S.POTOLOK_N


def test_sha_cover_new_files_and_card():
    assert len(S.code_sha()) == 64 and len(S.card_sha()) == 64
    assert all((S.G / "t1s4" / n).exists() for n in S.CODE_FILES)
