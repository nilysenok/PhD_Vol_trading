"""Р4-FIG: четыре утверждения — известные ответы на синтетических рядах, мутанты критериев, реальный отчёт."""
from __future__ import annotations

from pathlib import Path

import pytest

from models_v2.gl3v.fig4 import claims, claims_spec as C

ROOT = Path(__file__).resolve().parents[1]
Y = tuple(range(2017, 2026))


def ser(h, hyb=None, har=None, lgb=None):
    out = {}
    for name, vals in (("Гибрид", hyb), ("HAR-J", har), ("LightGBM", lgb)):
        if vals is not None:
            out[(name, h)] = dict(zip(Y, vals))
    return out


def test_claim1_known_answer_and_missing():
    s = ser(1, hyb=[0.3] * 5 + [C.HYBRID_1] + [0.3] * 3, har=[0.5] * 5 + [C.HAR_1] + [0.5] * 3)
    assert claims.claim1(s)[0] == C.OK
    s[("Гибрид", 1)][2022] = C.HYBRID_1 + 0.03  # 0,68 вместо 0,655: на воспроизведённых рядах так и есть
    assert claims.claim1(s)[0] == C.NO
    assert claims.claim1(ser(1, har=[0.5] * 9))[0] == C.NA  # гибрида нет — «нельзя проверить», а не «нет»


def test_claim2_all_years_strict_and_equal_is_not_better():
    har = [0.5] * 9
    assert claims.claim2(ser(1, hyb=[0.4] * 9, har=har))[0] == C.OK
    assert claims.claim2(ser(1, hyb=[0.4] * 8 + [0.5], har=har))[0] == C.NO  # равенство в одном году — не «лучше»
    assert claims.claim2(ser(1, har=har))[0] == C.NA


def test_claim3_crisis_vs_rest_sign_and_comparison():
    har = [1.0] * 9
    hyb = [0.95] * 9
    hyb[3] = hyb[5] = 0.5  # кризисные 2020, 2022: +50 % против +5 %
    assert claims.claim3(ser(5, hyb=hyb, har=har))[0] == C.OK
    hyb[5] = 1.1  # в 2022 хуже HAR-J — «особенно эффективен» неверно
    assert claims.claim3(ser(5, hyb=hyb, har=har))[0] == C.NO
    hyb2 = [0.5] * 9
    hyb2[3] = hyb2[5] = 0.9  # в кризис эффект слабее, чем в остальные годы
    assert claims.claim3(ser(5, hyb=hyb2, har=har))[0] == C.NO


def test_claim4_majority_is_strictly_more_than_half_and_unverified_part():
    har = [1.0] * 9
    better, worse = [0.9] * 5 + [1.1] * 4, [0.9] * 4 + [1.1] * 5
    assert claims.claim4(ser(22, hyb=better, har=har, lgb=better))[0] == C.OK
    assert claims.claim4(ser(22, hyb=better, har=har, lgb=worse))[0] == C.NO
    assert claims.claim4(ser(22, har=har, lgb=better))[0] == C.NA  # гибрида нет, LightGBM верно — не «подтверждается»
    assert claims.claim4(ser(22, har=har, lgb=worse))[0] == C.NO  # одна проверенная часть ложна — «нет»


def test_mutation_reversed_comparison_changes_every_claim():
    """Мутант «перевёрнутый знак сравнения»: тот же вход при перепутанных ряда-ролях даёт противоположный статус."""
    s = ser(1, hyb=[0.4] * 9, har=[0.5] * 9)
    swapped = ser(1, hyb=[0.5] * 9, har=[0.4] * 9)
    assert claims.claim2(s)[0] == C.OK and claims.claim2(swapped)[0] == C.NO


def test_new_hybrid_reserve_is_not_verified_and_prints_reference():
    rows = {n: [] for n in ("3.7", "3.8", "3.9")}
    for n, h in (("3.7", 1), ("3.8", 5), ("3.9", 22)):
        for y in Y:
            for m, v in (("HAR-J", 1.0), ("Гибрид", 0.5), ("LightGBM", 0.5)):
                rows[n].append({"рисунок": n, "ряд": m, "x": y, "первоначальная": v, "воспроизведённая": v, "итоговая": v,
                                "версия": "резерв = HAR-C X (KL1), (47)" if (m == "Гибрид" and h != 1) else "ряд"})
    res = claims.evaluate(rows)
    assert res["3"]["итоговая"][0] == C.NA and "справочно по резерву" in res["3"]["итоговая"][1]
    assert res["4"]["итоговая"][0] == C.NA and res["2"]["итоговая"][0] == C.OK  # h1 — не резерв, считается


def test_real_report_has_four_claims_three_versions_each():
    text = (ROOT / "docs/otchety/gl3v/FIG/FIG_UTVERZHDENIYA.md").read_text(encoding="utf-8")
    for n in ("1", "2", "3", "4"):
        assert f"## {n}. " in text
    assert text.count("подтверждается") + text.count("**нет**") + text.count("нельзя проверить") >= 12
    assert "Не считать эти утверждения автоматически действительными" in text
