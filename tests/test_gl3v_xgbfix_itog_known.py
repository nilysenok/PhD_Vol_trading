"""Итоговый отчёт XGBoost, известные ответы на синтетике: формулировки по числам, разбор гейтов, цели против источника, пропуски «нет в csv листа»."""
from __future__ import annotations

import csv
from pathlib import Path

from models_v2.gl3v.xgbfix import itog_base as B, itog_gates as G, itog_s0 as S0, itog_s7 as S7, itog_s7b as S7B, itog_text as T

TABL_ROWS = {"число входов": "4", "число деревьев (факт по якорям)": "180,1 (96–260) по 27 моделей; листьев 2", "зёрна": "3 (42, 43, 44)",
             "частота переоценки": "раз в год", "калибровка (КЛ)": "KL1"}


def write_csv(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def tree(tmp: Path, m17: str, goal: str = "0.500") -> B.Data:
    x = tmp / "docs/plany/xgb"
    write_csv(x / "spec/S2_ITOG.csv", [{"spec": "cur", "h": "5", "spec_id": "V.TEST", "M17": m17, "D1": "0.6", "n_rows": "10", "n_rows_strict": "9", "M17_strict": m17}])
    write_csv(x / "spec/S2_2019.csv", [{"spec": "cur", "h": "5", "spec_id": "V.TEST", "M17_2019": "0.4"}, {"spec": "orig", "h": "5", "spec_id": "V.ORIG", "M17_2019": "0.2"}])
    write_csv(x / "itog/TSELI.csv", [{"id": "full", "h": "5", "value": goal, "source": "docs/g.md:2"}, {"id": "test2019", "h": "5", "value": "0.300", "source": "docs/g.md:3"}])
    write_csv(x / "tabl28/TABL_2_8_PROEKT.csv", [{"h": "5", "параметр": k, "итоговая: значение": v} for k, v in TABL_ROWS.items()])
    (tmp / "docs").mkdir(exist_ok=True)
    (tmp / "docs/g.md").write_text("шапка\nцель full 0,500\nцель 2019 0,300\n", encoding="utf-8")
    return B.Data(tmp)


def test_horizon_line_below_goal_is_reached_with_negative_deviation(tmp_path):
    line = S0.horizon_line(tree(tmp_path, "0.4"), S0.row_of(tree(tmp_path, "0.4"), "cur", 5))
    assert "М17 full 0,4000" in line and "отклонение −20,00 %" in line
    # D1 того же ряда 0,6 выше цели 0,5: по бумагам достигнута, по годам не достигнута
    assert "D1 того же ряда 0,6000, отклонение +20,00 %" in line and line.endswith("цель по бумагам (М17) достигнута, по годам (D1) не достигнута.")


def test_horizon_line_above_goal_is_not_reached_with_plus_sign(tmp_path):
    D = tree(tmp_path, "0.6")
    line = S0.horizon_line(D, S0.row_of(D, "cur", 5))
    assert "отклонение +20,00 %" in line and line.endswith("цель по бумагам (М17) не достигнута, по годам (D1) не достигнута.")


def test_fact_equal_to_goal_is_reached_and_deviation_zero_without_sign(tmp_path):
    D = tree(tmp_path, "0.5")
    line = S0.horizon_line(D, S0.row_of(D, "cur", 5))
    assert "отклонение 0,00 %" in line and "по бумагам (М17) достигнута" in line


def test_d1_at_or_below_goal_is_reached_by_years(tmp_path):
    D = tree(tmp_path, "0.4")
    write_csv(tmp_path / "docs/plany/xgb/spec/S2_ITOG.csv", [{"spec": "cur", "h": "5", "spec_id": "V.TEST", "M17": "0.4", "D1": "0.5", "n_rows": "10",
                                                              "n_rows_strict": "9", "M17_strict": "0.4"}])
    line = S0.horizon_line(B.Data(tmp_path), S0.row_of(B.Data(tmp_path), "cur", 5))
    assert line.endswith("по бумагам (М17) достигнута, по годам (D1) достигнута.") and "D1 того же ряда 0,5000, отклонение 0,00 %" in line


def test_reach_both_words_for_all_four_cases():
    assert T.reach_both(0.4, 0.4, 0.5) == "цель по бумагам (М17) достигнута, по годам (D1) достигнута"
    assert T.reach_both(0.4, 0.6, 0.5) == "цель по бумагам (М17) достигнута, по годам (D1) не достигнута"
    assert T.reach_both(0.6, 0.4, 0.5) == "цель по бумагам (М17) не достигнута, по годам (D1) достигнута"
    assert T.reach_both(0.6, 0.6, 0.5) == "цель по бумагам (М17) не достигнута, по годам (D1) не достигнута"


def test_difference_word_follows_p_against_alpha():
    assert T.diff_word(0.04) == "подтверждено" and T.diff_word(0.05) == "не подтверждено" and T.diff_word(0.2) == "не подтверждено"
    assert T.p_mark(0.04).startswith("< ") and T.p_mark(0.05).startswith("≥ ")


def test_remain_phrase_share_and_sign_change():
    assert T.remain_phrase(-10.0, -20.0) == "остаётся 50,0 % разницы без калибровки"
    assert T.remain_phrase(-10.0, -10.0) == "остаётся 100,0 % разницы без калибровки"
    assert T.remain_phrase(2.0, -5.0) == "знак разницы меняется" and T.remain_phrase(2.0, 0.0) == "знак разницы меняется"


def test_missing_number_is_gap_not_recomputed(tmp_path):
    D = tree(tmp_path, "")
    line = S0.horizon_line(D, S0.row_of(D, "cur", 5))
    assert line == "h5: нет числа" and any(g[1] == "spec/S2_ITOG.csv" and "M17" in g[2] for g in D.gaps)


def test_goal_count_2019_known_answer(tmp_path):
    D = tree(tmp_path, "0.4")
    # текущая 0,4 > 0,300 не достигает; исходная 0,2 ≤ 0,300 достигает; остальные горизонты без строк — не считаются достигнутыми
    assert S0.goal2019_line(D).startswith("Цель теста 2019: текущие версии достигают её на 0 из 3 горизонтов, исходная спецификация — на 1 из 3")


def test_verdict_line_percent_for_p4_and_flags(tmp_path):
    x = tmp_path / "docs/plany/xgb"
    write_csv(x / "h22/VERDIKT.csv", [
        {"window": "osn", "id": "П1", "rule": "r1", "value": "1.05", "threshold": "1.1", "ok": "True"},
        {"window": "osn", "id": "П4", "rule": "r4", "value": "0.3783", "threshold": "0.1", "ok": "False"},
        {"window": "osn", "id": "ВЕРДИКТ", "rule": "запас неустойчив", "value": "", "threshold": "", "ok": ""}])
    write_csv(x / "spec/S2_ITOG.csv", [{"spec": "cur", "h": "22", "spec_id": "V22", "M17": "1", "D1": "1"}])
    line = S0.verdict_line(B.Data(tmp_path))
    assert "П1 выполнено (1,0500 при пороге 1,100)" in line and "П4 не выполнено (37,83 % при пороге 10,00 %)" in line and "запас неустойчив" in line


def test_goal_problems_empty_when_source_line_has_the_number(tmp_path):
    assert B.goal_problems(tree(tmp_path, "0.4")) == []


def test_goal_problems_names_goal_when_source_has_other_number(tmp_path):
    D = tree(tmp_path, "0.4", goal="0.510")
    assert any("цель full h=5 = 0,510" in p for p in B.goal_problems(D))


def test_goal_without_source_is_problem(tmp_path):
    D = tree(tmp_path, "0.4")
    write_csv(tmp_path / "docs/plany/xgb/itog/TSELI.csv", [{"id": "full", "h": "5", "value": "0.5", "source": ""}])
    assert any("без источника" in p for p in B.goal_problems(B.Data(tmp_path)))


GATES = """# Гейты
## G1. первый
CHECK: x
EVIDENCE: вывод есть
## G2. второй
EVIDENCE (в ходе): pending
## G3. третий
ABANDON: G3 причина
EVIDENCE: что-то
## G4. четвёртый
ABANDON: G4 причина
#### G4 закрыт позже
EVIDENCE: итог
## G5. пятый
EVIDENCE:
закрыто 2 из 5
"""


def test_gate_registry_known_answer():
    s = G.summarize(G.parse_gates(GATES))
    assert (s["total"], s["closed"], s["abandon"], s["pending"]) == (5, 2, 1, 2)
    assert s["open"] == ["G2", "G3", "G5"] and G.sheet_registry_line(GATES) == (2, 5)


def test_pending_gate_is_not_closed_even_with_other_text():
    g = G.parse_gates("## G1 x\nEVIDENCE: pending\n")[0]
    assert not g.closed and g.pending == 1


def test_gate_without_evidence_line_is_not_closed():
    assert not G.parse_gates("## G1 x\nCHECK: y\n")[0].closed


def test_text_words_known_answers():
    assert T.reach(1.0, 1.1) == "достигнута" and T.reach(1.2, 1.1) == "не достигнута" and T.reach(1.1, 1.1) == "достигнута"
    assert T.vs_word(-0.1) == "лучше" and T.vs_word(0.1) == "хуже" and T.vs_word(0.0) == "без разницы"
    assert abs(T.dev_pct(0.45, 0.5) + 10.0) < 1e-12 and T.flag_word(True) == "выполнено" and T.flag_word(False) == "не выполнено"
    assert T.sign_dependence([("A", 1.0), ("B", -1.0)]).startswith("знак зависит от базы: положительная против A")


def test_number_formats_comma_minus_and_tiny_p():
    assert B.dec(0.62283) == "0,6228" and B.dec(-0.5, 2) == "−0,50" and B.dec(-0.00001, 2) == "0,00"
    assert B.pct(7.8567, 2, True) == "+7,86 %" and B.pct(-8.5, 2, True) == "−8,50 %" and B.pval(1e-9) == "<0,0001" and B.intf(39488) == "39 488"


def test_gate_closed_count_in_report_is_parse_not_sheet_claim(tmp_path):
    x = tmp_path / "docs/plany/xgb/h5"
    x.mkdir(parents=True)
    (x / "GATES.md").write_text(GATES, encoding="utf-8")
    D = B.Data(tmp_path)
    rows, tot = S7.gate_rows(D)
    assert tot["closed"] == 2 and tot["total"] == 5 and rows[0][2] == "2" and rows[0][-1] == "да"


def test_sheet_claims_of_two_circles_are_summed_and_mismatch_is_shown(tmp_path):
    x = tmp_path / "docs/plany/xgb/h5"
    x.mkdir(parents=True)
    # два круга: «закрыто 1 из 1» + «закрыто 1 из 1» против трёх заголовков с EVIDENCE → запись 2 из 2 ≠ разбору 3 из 3
    text = "## G1 a\nEVIDENCE: ok\nзакрыто 1 из 1\n## G2 b\nEVIDENCE: ok\n## G3 c\nEVIDENCE: ok\nзакрыто 1 из 1\n"
    (x / "GATES.md").write_text(text, encoding="utf-8")
    D = B.Data(tmp_path)
    rows, tot = S7.gate_rows(D)
    assert S7.own_total(text) == (2, 2) and (tot["closed"], tot["total"]) == (3, 3) and rows[0][-1] == "нет"
    assert "закрыто 2 из 2 (записи по кругам: 1 из 1 + 1 из 1)" in rows[0][5]
    assert any("не совпала с разбором (3 из 3)" in ln for ln in S7.gates_block(D))


def test_analyst_check_is_found_by_gate_text_not_assumed(tmp_path):
    x = tmp_path / "docs/plany/xgb"
    (x / "h22").mkdir(parents=True)
    (x / "spec").mkdir(parents=True)
    (x / "cikly").mkdir(parents=True)
    (x / "h22/GATES.md").write_text("## G1 x\nEXPECT: как у аналитика\nEVIDENCE: ok\n## G2 y\nEVIDENCE: ok\n", encoding="utf-8")
    (x / "spec/GATES.md").write_text("## G1 x\nEVIDENCE: ok\n", encoding="utf-8")
    (x / "cikly/K2_h22.md").write_text("x", encoding="utf-8")
    D = B.Data(tmp_path)
    assert S7B.analyst_gates(D, "h22") == ["G1"] and S7B.analyst_gates(D, "spec") == []
    text = "\n".join(S7B.analyst_block(D))
    assert "найдена на листах: h22;" in text and "не найдена на листах: spec, h5, razl" in text
