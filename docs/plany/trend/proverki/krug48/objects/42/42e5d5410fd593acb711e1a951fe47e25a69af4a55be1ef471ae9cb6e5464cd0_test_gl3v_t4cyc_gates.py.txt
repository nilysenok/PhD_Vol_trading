"""Р11-CYC: гейты G1–G9 на реальных входах и мутации (подмена числа, знак/«лучше–хуже», C14/C15 в итог гибрида, счёт по хвосту реестра, `--check` пишет)."""
from __future__ import annotations

import pytest

from models_v2.gl3v.t4cyc import build, checks, facts, report, run
from models_v2.gl3v.t4cyc.build import FILES, OUT
from models_v2.gl3v.t4cyc.src import P, T4, Src


@pytest.fixture(scope="module")
def honest():
    src = Src()
    return src, build.gather(src)


def test_g2_repro_equals_report_v(honest):
    src, d = honest
    n, diffs = checks.repro_diffs(src, d)
    assert n == 32 and diffs == []


def test_g3_c11_c13_v3_v2_equal_report(honest):
    src, d = honest
    d3, d2, probs = checks.c11c13_diffs(src, d)
    assert (d3, d2, probs) == ([], [], [])
    assert d["reg"][13] == {"reg": 61, "res": 0}


def test_g4_every_rejected_reason_is_verbatim(honest):
    src, d = honest
    total, ok, bad = checks.reasons_diffs(src, d)
    assert total == ok and total > 250 and bad == []


def test_g5_abl_equals_md_section_1(honest):
    src, d = honest
    n, diffs = checks.abl_diffs(src, d)
    assert n == 42 and diffs == []


def test_g6_status_is_last_row_per_object(honest):
    _, d = honest
    assert d["status"][12] == "воспроизведено: 5; с замечаниями: 5; иной вердикт: 0"
    assert d["status"][11] == facts.WAIT and d["status"][13] == facts.WAIT


def test_g7_lgb_block_outside_hybrid_total(honest):
    src, d = honest
    assert report.lgb_block_diffs(src, d) == []
    t = build.totals(d)
    assert all(r["cycle"] not in ("C14", "C15") for r in d["rows"] + d["steps"]) and [x["h"] for x in t] == ["1", "5", "22"]


def test_g9_check_reads_and_does_not_write(honest, capsys):
    src, d = honest
    assert report.check_diffs(src, d) == []
    before = report.snapshot(src)
    assert report.check(src) == 0 and report.snapshot(src) == before
    assert capsys.readouterr().out.strip() == "CYC.md совпадает с пересборкой; файлов записано 0; N цикла по своим id"


def test_g9_registry_rows_of_other_teams_do_not_change_the_report(honest):
    src, d = honest
    extra = "reg,X-1,T1,C99,full,1,a,b,2026-12-02T00:00:00,,\nreg,X-2,T3,C13,full,1,a,b,2026-12-02T00:00:00,,\nres,X-3,T4,C99,dev,1,a,b,2026-12-02T00:00:00,0.3,\n"
    text = src.text(facts.REESTR)
    src2 = Src(overlay={facts.REESTR: text + ("" if text.endswith("\n") else "\n") + extra})
    assert report.check_diffs(src2) == []  # строки после выпуска R12 чужих команд и цикла не влияют


def test_inputs_cli_and_unknown_flag(capsys):
    assert run.main(["--inputs-check"]) == 0
    assert run.main(["--help"]) == 2 and report.main(["--help"]) == 2 and report.main([]) == 2
    assert "использование" in capsys.readouterr().out


# ---- мутации -------------------------------------------------------------------------------------------------------------------------------------------------

def _over(src: Src, name: str, old: str, new: str) -> Src:
    text = src.text(OUT + FILES[name])
    assert old in text, f"в {name} нет {old!r}"
    return Src(overlay={OUT + FILES[name]: text.replace(old, new, 1)})


def test_mutant_substituted_number_in_document_is_caught(honest):
    src, d = honest
    for name, old, new in (("doc", "0,2809", "0,2810"), ("table", "0,3702", "0,3703")):
        assert report.check_diffs(_over(src, name, old, new), d) != []


def test_mutant_flipped_sign_and_better_worse_are_caught(honest):
    src, d = honest
    assert report.check_diffs(_over(src, "doc", "| 4,87 |", "| -4,87 |"), d) != []
    assert report.check_diffs(_over(src, "doc", " | не принята | 4,87", " | принята | 4,87"), d) != []
    assert report.check_diffs(_over(src, "reasons", ",не принята,нет,-0.194639,", ",не принята,нет,0.194639,"), d) != []
    assert report.check_diffs(_over(src, "reasons", ",не принята,нет,-0.194639,", ",принята,нет,-0.194639,"), d) != []
    assert report.check_diffs(_over(src, "doc", "лет лучше основы", "лет хуже основы"), d) != []


def test_mutant_substituted_number_in_source_is_caught_by_report_v():
    base = Src()
    text = base.text(T4 + "C8/C8_DEV.md")
    assert "М17 dev 0.2695" in text
    src = Src(overlay={T4 + "C8/C8_DEV.md": text.replace("М17 dev 0.2695", "М17 dev 0.2690")})
    assert checks.repro_diffs(src)[1] != []


def test_mutant_c14_c15_counted_in_hybrid_total_is_caught(honest):
    src, d = honest
    d2 = dict(d, rows=d["rows"] + [dict(d["rows"][0], cycle="C14", n=14)])
    assert any("C14/C15 есть в строках гибрида" in x for x in report.lgb_block_diffs(src, d2))
    d3 = dict(d, steps=d["steps"] + [dict(d["steps"][0], cycle="C15")])
    assert report.lgb_block_diffs(src, d3) != []
    mut = Src(overlay={OUT + FILES["table"]: src.text(OUT + FILES["table"]) + "C14,1,О,М17,x,0,,ничего,0,,,,,0,0,да,,\n"})
    assert any("попали в таблицу гибрида" in x for x in report.lgb_block_diffs(mut, d))
    nomark = Src(overlay={OUT + FILES["lgb"]: src.text(OUT + FILES["lgb"]).replace("циклы LightGBM, не гибрид", "циклы")})
    assert report.lgb_block_diffs(nomark, d) != []


def test_mutant_registry_count_by_tail_is_caught(honest, monkeypatch):
    src, d = honest

    def by_tail(s, key):  # мутант: считает по последним 61 строкам файла, а не по id цикла
        rows = s.csv(facts.REESTR)[-61:]
        return {"reg": sum(1 for r in rows if r["team"] == "T4" and r["kind"] == "reg"), "res": sum(1 for r in rows if r["team"] == "T4" and r["kind"] == "res")}

    monkeypatch.setattr(facts, "reestr_counts", by_tail)
    d2 = build.gather(src)
    d3, d2_, probs = checks.c11c13_diffs(src, d2)
    assert probs != [] and report.check_diffs(src, d2) != []


def test_mutant_check_that_writes_is_caught(honest, tmp_path, monkeypatch):
    src, _ = honest
    root = tmp_path
    (root / OUT).mkdir(parents=True)
    fake = Src(root=root)

    def writing(s, d=None):
        (s.root / OUT / "STRAY.txt").write_text("запись из --check", encoding="utf-8")
        return []

    monkeypatch.setattr(report, "check_diffs", writing)
    assert report.check(fake) == 1  # лишний файл в каталоге выходов замечен снимком


def test_mutant_paraphrased_reason_is_caught(honest, monkeypatch):
    src, d = honest
    steps = [dict(s) for s in d["steps"]]
    k = next(i for i, s in enumerate(steps) if s["decision"] == "не принята" and s["reason"].startswith("а<0,5%"))
    steps[k]["reason"] = steps[k]["reason"].replace("а<0,5%", "малый эффект")
    total, ok, bad = checks.reasons_diffs(src, dict(d, steps=steps))
    assert ok == total - 1 and len(bad) == 1


def test_mutant_gate_letters_not_matching_flags_are_caught(honest):
    src, d = honest
    steps = [dict(s) for s in d["steps"]]
    k = next(i for i, s in enumerate(steps) if s["decision"] == "не принята" and s["reason"].startswith("а<0,5%") and len(s["gates"]) == 6)
    steps[k]["gates"] = "111111"  # флаги ворот не согласованы с буквами причины
    total, ok, bad = checks.reasons_diffs(src, dict(d, steps=steps))
    assert ok == total - 1 and len(bad) == 1


def test_mutant_abl_decision_changed_is_caught(honest):
    src, d = honest
    text = src.text(P + "T4/ABL/ABL_TABLE.csv")
    assert ",необходима" in text
    n, diffs = checks.abl_diffs(Src(overlay={P + "T4/ABL/ABL_TABLE.csv": text.replace(",необходима,необходима", ",кандидат на исключение,кандидат на исключение", 1)}))
    assert diffs != []
