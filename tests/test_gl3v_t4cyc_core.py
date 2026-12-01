"""Р11-CYC: модули листа на синтетике с известным ответом (подложенные входы подменяются в памяти через `Src(overlay=...)`)."""
from __future__ import annotations

import pytest

from models_v2.gl3v.t4cyc import abl, facts, inputs, ladder, lgb
from models_v2.gl3v.t4cyc.doc import esc
from models_v2.gl3v.t4cyc.src import P, T4, CycError, Src, fmt, md_rows

R1_COLS = "h,slot,name,role,m17_base,m17_alt,adv,adv_d1,years_better,year_worst,tickers_better,p_dm,a,b,c,d,e42,f_ctl,base_pass,pass,accepted,reason"


def _r1(rows: list) -> str:
    return "\n".join([R1_COLS] + [",".join(str(x) for x in r) for r in rows]) + "\n"


def _row(name, role, base, alt, ok, reason, h=1, accepted=None):
    g = "True" if ok else "False"
    acc = g if accepted is None else ("True" if accepted else "False")
    return [h, "S1", name, role, base, alt, 0.05, 0.05, 4, 0.0, 15, 0.01, g, g, g, g, g, g, g, g, acc, f'"{reason}"']


def test_ladder_after_is_last_accepted_not_first():
    src = Src(overlay={T4 + "C3/C3_R1.csv": _r1([_row("A1", "cand", 0.40, 0.38, True, "прошла"), _row("A2", "cand", 0.38, 0.35, True, "прошла"),
                                                  _row("A3", "cand", 0.35, 0.36, False, "а<0,5%")]),
                       T4 + "C3/C3_DEV.md": "# цикл 3, счёт на шкале О\n"})
    rows, steps = ladder.ladder_1_6(src, 3, ["C3/C3_R1.csv"])
    r = rows[0]
    assert (r["accepted"], r["n_acc"], r["n_r1"], r["f_before"], r["f_after"], r["scale"]) == ("A1, A2", 2, 3, "0,4000", "0,3500", "О")
    assert [s["decision"] for s in steps] == ["принята", "принята", "не принята"]
    assert steps[2]["reason"] == "а<0,5%" and steps[2]["gates"] == "000000"


def test_ladder_nothing_accepted_keeps_base():
    src = Src(overlay={T4 + "C3/C3_R1.csv": _r1([_row("A1", "cand", 0.40, 0.41, False, "а<0,5%")]), T4 + "C3/C3_DEV.md": "# x на шкале С\n"})
    r = ladder.ladder_1_6(src, 3, ["C3/C3_R1.csv"])[0][0]
    assert (r["accepted"], r["f_before"], r["f_after"], r["scale"]) == ("ничего", "0,4000", "0,4000", "С")


def test_passed_but_not_accepted_gets_final_reason_from_file_columns():
    src = Src(overlay={T4 + "C3/C3_R1.csv": _r1([_row("A1", "control", 0.40, 0.38, True, "прошла", accepted=False)]), T4 + "C3/C3_DEV.md": "# x на шкале О\n"})
    s = ladder.ladder_1_6(src, 3, ["C3/C3_R1.csv"])[1][0]
    assert s["decision"] == "не принята" and s["reason"] == "прошла" and s["reason_final"].startswith("accepted=False в файле")


def test_verify_last_row_wins_and_comma_in_object():
    head = "объект,вердикт,sha256,время,примечание\n"
    rows = ("T4C9H1.unit_h1_O (HG1 h1, не принят),воспроизведено,—,30.11 15:34,x\n"
            "T4C9H5.F.full_h5 (F5c full),воспроизведено,—,30.11 15:34,первая\n"
            "T4C9H5.F.full_h5 (F5c full),расхождение,—,01.12 10:00,вторая\n"
            "Таблица 3.1,воспроизведено,—,28.11,z\n")
    src = Src(overlay={facts.VERIFY: head + rows})
    last = facts.verify_last(src, 9)
    assert last == {"T4C9H1.unit_h1_O (HG1 h1, не принят)": "воспроизведено", "T4C9H5.F.full_h5 (F5c full)": "расхождение"}
    assert facts.status_text(last) == "воспроизведено: 1; с замечаниями: 0; иной вердикт: 1 (T4C9H5.F.full_h5 (F5c full): расхождение)"
    first_wins = {}
    for r in facts.verify_table(src):
        if facts.is_cycle(9, r):
            first_wins.setdefault(r["объект"], r["вердикт"])
    assert first_wins != last  # мутант «первая строка» отличим от правильного ответа
    assert facts.verify_last(src, 8) == {} and facts.status_text({}) == facts.WAIT


def test_is_cycle_does_not_take_c10_for_c1():
    r = {"объект": "C10_DEV.md / C10_R1.csv", "примечание": "VERIFY_C10: ok"}
    assert facts.is_cycle(10, r) and not facts.is_cycle(1, r)
    assert facts.is_cycle(11, {"объект": "C11A_DEV.md", "примечание": ""})
    assert not facts.is_cycle(1, {"объект": "T4C12H1.F.full_h1", "примечание": ""})


def test_reestr_counts_by_own_cycle_id_not_tail():
    head = "kind,id,team,cycle,scope,h,code_sha,params_sha,time,qlike_dev,note\n"
    body = "".join(f"{k},i{n},{t},{c},dev,1,a,b,2026-12-01T00:00:00,,\n" for n, (k, t, c) in enumerate(
        [("reg", "T4", "C13"), ("reg", "T4", "C13"), ("res", "T4", "C12"), ("reg", "T1", "C13"), ("reg", "T4", "C11A"), ("reg", "T4", "C99"), ("res", "T4", "C13")]))
    src = Src(overlay={facts.REESTR: head + body})
    assert facts.reestr_counts(src, 13) == {"reg": 2, "res": 1}
    assert facts.reestr_counts(src, 11) == {"reg": 1, "res": 0}  # C11 и C11A — свои id
    tail = [r for r in src.csv(facts.REESTR)][-2:]  # мутант «по хвосту реестра» даёт другое число
    assert sum(1 for r in tail if r["team"] == "T4" and r["cycle"] == "C13" and r["kind"] == "reg") != 2


def test_abl_decisions_parse_nested_parentheses():
    md = ("# x\n\n## 1. Итог\n\n- **h = 1 (HGT).** Необходимы (выключение не проходит (42)): T0, L0. Кандидаты на исключение (проходят (42), устойчивость; не выполнено): F_r5. "
          "Не приняты по устойчивости: G2, JOINT. Не приняты по значимости: нет.\n- Состав JOINT (h1): r5.\n\n## 2. Дерево\n")
    got = abl.md_decisions(Src(overlay={abl.ABL_MD: md}))
    assert got == {("1", "T0"): "необходима", ("1", "L0"): "необходима", ("1", "F_r5"): "кандидат на исключение",
                   ("1", "G2"): "не принято: устойчивость", ("1", "JOINT"): "не принято: устойчивость"}
    with pytest.raises(CycError):
        abl.md_decisions(Src(overlay={abl.ABL_MD: md.replace("Не приняты по значимости", "Иное")}))


def test_outcome_parses_c7_and_c8_known_text():
    c7 = "# C7\n\n## h = 5\n\n**Итог.** принята ступень ANC (ворот нет (B0 = ядро)); F М17 dev 0.3682 против B0 0.3708; Λ x\n"
    c8 = "# C8\n\n## h = 1\n\n**Итог.** R1 прошли: HH½. **принят F = HH½** (путь); М17 dev 0.2695 против B0 0.2725 (+1.10 %). Точная по (92) y\n"
    o7 = ladder.outcome(Src(overlay={T4 + "C7/C7_DEV.md": c7}), 7, 5)
    o8 = ladder.outcome(Src(overlay={T4 + "C8/C8_DEV.md": c8}), 8, 1)
    assert (o7["acc"], o7["F"], o7["B0"]) == ("ANC", "0.3682", "0.3708") and (o8["acc"], o8["F"], o8["B0"]) == ("HH½", "0.2695", "0.2725")
    with pytest.raises(CycError):
        ladder.outcome(Src(overlay={T4 + "C8/C8_DEV.md": c8}), 8, 22)


def test_inputs_sha_mutation_and_missing_file_caught():
    src = Src(overlay={P + "T4/C1/C1_R1.csv": "подмена\n"})
    bad, line = inputs.check(src)
    assert any("C1_R1.csv" in b for b in bad) and "ОТКАЗ" in line
    assert inputs.check(Src())[1] == "входы: ok; циклов гибрида 14 из 14 (C0–C13); циклов LightGBM 2 из 2 (C14, C15)"


def test_lgb_blocks_real_counts():
    c14, c15 = lgb.c14(Src()), lgb.c15(Src())
    assert len(c14) == 10 and sum(1 for x in c14 if x["decision"] == "не принята") == 5 and len(c15) == 7
    assert all(x["in_hybrid_total"] == "нет" and x["block"] == lgb.MARK for x in c14 + c15)
    assert all(x["reason"].startswith("не принята R2") for x in c14 if x["decision"] == "не принята")


def test_md_rows_and_formatting_helpers():
    t = "## (в) x\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n## (в2) y\n| z |\n|---|\n| 9 |\n"
    assert md_rows(t, "## (в) ") == [["1", "2"]]
    assert fmt(0.28095, 4) == "0,2810" or fmt(0.28095, 4) == "0,2809"
    assert fmt(None) == "—" and fmt(float("nan")) == "—" and esc("a|b\nc") == "a\\|b c"
