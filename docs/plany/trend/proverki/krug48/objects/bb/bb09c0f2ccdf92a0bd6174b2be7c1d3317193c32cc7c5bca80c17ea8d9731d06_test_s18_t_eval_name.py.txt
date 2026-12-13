"""S-T-FIX (Ж-262/Ж-263), тестировщик: имена выходов прежнего этапа Ж-256 (S_T_TABLE / YEARS / SLICES / TRIMSETS .csv, S_T_REPORT.md) не должны встречаться
в модулях этапа N1.6 (`t_eval*`, `t_doc*`, `t_walk*`, `t_reg`, `t_run`, `t_data*`, `t_model`): у них имена `S_TL_*`. Исключены `t_table`, `t_slices`, `t_report`, `t_chk`, `t_spec_chk` (прежний этап и спецификация).
Тест читает только исходники."""
import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "models_v2/s18"
OLD = re.compile(r"S_T_(?:TABLE\.csv|YEARS\.csv|SLICES\.csv|TRIMSETS\.csv|REPORT\.md)")
KEEP = {"t_table.py", "t_slices.py", "t_report.py", "t_chk.py", "t_spec_chk.py"}
PAT = ("t_eval*.py", "t_doc*.py", "t_walk*.py", "t_reg.py", "t_run.py", "t_data*.py", "t_model.py")


def files() -> list:
    return sorted({p for g in PAT for p in SRC.glob(g)} - {SRC / n for n in KEEP})


def hits(text: str) -> list:
    return OLD.findall(text)


def test_scanner_known_answer_and_file_set():
    assert hits('REPORT = "S_T_REPORT.md"') == ["S_T_REPORT.md"] and hits("`S_T_TABLE.csv`, S_T_YEARS.csv") == ["S_T_TABLE.csv", "S_T_YEARS.csv"]
    assert hits('"S_TL_REPORT.md" S_T_C0.csv S_T_DATA.md') == []
    names = {p.name for p in files()}
    assert {"t_eval.py", "t_doc.py", "t_walk.py", "t_reg.py", "t_model.py"} <= names and not names & KEEP


def test_no_module_refers_to_old_stage_output_names():
    bad = {p.name: hits(p.read_text(encoding="utf-8")) for p in files()}
    assert {k: v for k, v in bad.items() if v} == {}
