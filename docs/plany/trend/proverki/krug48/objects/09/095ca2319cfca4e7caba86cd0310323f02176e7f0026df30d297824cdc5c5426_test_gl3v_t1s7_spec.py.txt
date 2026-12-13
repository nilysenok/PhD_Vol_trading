"""T1S7 (спецификации): сложность по известному ответу (h = 1: 5 параметров, h = 5: 21), кандидаты и идентификаторы, потолок N, у каждой версии есть скачок (кроме контроля HAR-RV),
кандидаты не повторяют завершённые эксперименты карточки (таблица «проверено» против таблицы «кандидаты»), охрана: код и карточка влияют на sha."""
from __future__ import annotations

import re

import pytest

from models_v2.gl3v.t1s7 import run as R, spec as S


def card_tables() -> tuple:
    text = S.CARD.read_text(encoding="utf-8")
    checked = text.split("## 1.")[1].split("## 2.")[0]
    cands = text.split("## 2.")[1].split("Определения.")[0]
    return checked, cands


def test_base_complexity_known_answer():
    b1, b5 = S.base_spec(1), S.base_spec(5)
    assert (S.n_params(b1, "KL0"), S.n_slopes(b1), S.n_components(b1, "KL0"), S.refits(b1.k)) == (5, 3, 1, 5)
    assert (S.n_params(b5, "KL1"), S.n_slopes(b5), S.n_components(b5, "KL1"), S.refits(b5.k)) == (21, 3, 2, 9)


def test_candidate_complexity_known_answer():
    e2, g, p6, p3 = S.build(1, "E2"), S.build(1, "G94"), S.build(5, "P6"), S.build(5, "P3")
    assert (S.n_params(e2, "KL0"), S.n_slopes(e2), S.n_hyper(e2)) == (4, 2, 0)
    assert (S.n_params(g, "KL0"), S.n_slopes(g), S.n_hyper(g)) == (4, 2, 1)
    assert (S.n_params(p6, "KL1"), S.n_intercepts(p6), S.n_hyper(p6)) == (3 + 6 + 1, 6, 1)
    assert (S.n_params(p3, "KL1"), S.n_intercepts(p3)) == (3 + 3 + 1, 3)
    z = S.build(5, "Z.E2P6")
    assert (S.n_params(z, "KL1"), S.n_slopes(z), S.n_hyper(z)) == (2 + 6 + 1, 2, 1)
    assert S.n_params(S.build(5, "E2"), "KL1") == 20 and S.n_params(S.build(5, "G80"), "KL1") == 20


def test_names_ids_and_limits():
    assert S.comps_of("Z.E2P6") == ("E2", "P6") and S.comps_of("G94") == ("G94",) and S.combo_name(("E2", "P3")) == "Z.E2P3"
    assert len(S.ids_of(1, "E2", S.build(1, "E2"))) == 1 and len(S.ids_of(5, "E2", S.build(5, "E2"))) == 6  # h = 1: калибровка внутри модели — одна пара
    assert S.pair_id(5, "P6", "KL1") == "T1-S7-h5-P6.KL1" and S.full_id(1, "E2") == "T1-S7-h1-FE2"
    n = len(R.plan_ids())
    assert n == 4 + 36 and n + 6 + 4 <= S.POTOLOK_N  # dev по плану + сочетание h = 5 + full ≤ 4 — в пределах 50


def test_groups_only_at_h5_and_unknown_component_refused():
    with pytest.raises(ValueError):
        S.build(1, "P6")
    with pytest.raises(ValueError):
        S.apply(S.base_spec(5), "R3")


def test_every_candidate_keeps_jump_and_control_is_the_only_without_jump_rule_101():
    for h in S.HS:
        for n in S.SINGLES[h]:
            assert S.build(h, n).jump, (h, n)
        assert not S.build(h, S.CONTROL).jump
    assert S.n_slopes(S.build(5, S.CONTROL)) == 2


def test_card_exists_and_sha_pinned_to_text():
    assert S.CARD.exists() and len(S.card_sha()) == 64 and len(S.code_sha()) == 64


def test_candidates_are_not_repeats_of_checked_experiments_not_repeat():
    """Таблица «проверено» (П1–П28) и таблица «кандидаты» не пересекаются по сути: ни один кандидат не назван в проверенном как отдельная строка с тем же измерением, а правила карточки названы."""
    checked, cands = card_tables()
    ids = re.findall(r"^\| (E2|G94|G80|P6|P3) \|", cands, re.M)
    assert ids == ["E2", "G94", "G80", "P6", "P3"]
    assert not re.search(r"^\| П\d+ \| .*\b(E2|G94|G80|P6|P3)\b", checked, re.M)  # кандидат не значится в проверенном
    assert len(re.findall(r"^\| П\d+ \|", checked, re.M)) == 28
    # E2 отличается от проверенных П9–П10 (E1: только w + m) тем, что объединяет и дневной член
    assert "x^d+x^w+x^m" in cands and "ln RV^w + ln RV^m" in checked and "x^d+x^w+x^m" not in checked
    # каждая строка проверенного имеет источник
    assert all(row.rstrip().endswith("|") and row.split("|")[-2].strip() for row in re.findall(r"^\| П\d+ \|.*$", checked, re.M))


def test_mutant_candidate_listed_as_checked_would_be_caught():
    checked, cands = card_tables()
    bad = checked + "\n| П29 | один коэффициент у E2 | 1 | 0,5 / 1,0 | не принято | S9 |\n"
    assert re.search(r"^\| П\d+ \| .*\b(E2|G94|G80|P6|P3)\b", bad, re.M)  # мутантный текст проверка видит
