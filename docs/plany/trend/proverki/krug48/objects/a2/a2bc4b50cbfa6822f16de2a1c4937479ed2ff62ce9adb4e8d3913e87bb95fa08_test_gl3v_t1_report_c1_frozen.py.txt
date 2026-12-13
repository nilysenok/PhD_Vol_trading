"""T1-F2: отчёт закрытого цикла 1 (`t1.report`) считает пары T1 только по строкам цикла 1 — записи цикла 2 того же команды
не меняют `--check` (№ 178 / 212 б, второй источник: счётчик пар T1, не только N программы)."""
from __future__ import annotations

import shutil
import types

import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from tests.gl3v_t1_helpers import ROOT, real

DOCS_REAL = ROOT / "docs/otchety/gl3v/T1/C1"
SHA = "b" * 64


@pytest.fixture
def rep(tmp_path, monkeypatch):
    R = real("report")
    docs = tmp_path / "docs"
    shutil.copytree(DOCS_REAL, docs)
    reg = tmp_path / "REESTR.csv"
    for i in (1, 2):
        reestr.register(f"T1-C1-Z{i}", "T1", "1", "dev", SHA, SHA, h=5, path=reg)
    monkeypatch.setattr(R, "DOCS", docs)
    monkeypatch.setattr(R, "years_table", lambda: pd.DataFrame({"h": [1], "series": ["K0"], "D1": [0.5], "D2": [0.4]}))
    monkeypatch.setattr(R, "reestr", types.SimpleNamespace(read=lambda: reestr.read(reg), n_program=lambda: reestr.n_program(reg)))
    (docs / "C1_DEV.md").write_text(R.build())
    R.reg_path = reg
    return R


def test_check_independent_of_t1_cycle2_registry_rows(rep):
    assert rep.check()
    for i in range(3):
        reestr.register(f"T1-C2-Q{i}", "T1", "2", "dev", SHA, SHA, h=22, path=rep.reg_path)
    assert rep.check(), "`t1.report --check` покраснел от строк цикла 2 команды T1"


def test_cycle1_count_changes_report(rep):
    """контроль мутации «фильтр цикла отброшен в другую сторону»: новая пара цикла 1 обязана менять отчёт."""
    reestr.register("T1-C1-Z3", "T1", "1", "dev", SHA, SHA, h=1, path=rep.reg_path)
    assert not rep.check()
