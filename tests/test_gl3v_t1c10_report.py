"""T1 цикл 10: отчёты C10_DEV/C10_FULL из таблиц — `--check` ничего не пишет, ловит подменённое число, перевёрнутое слово/знак; в генераторе нет вписанных чисел; живой реестр не читается.
Работает на копии боевых таблиц (если их нет — тест пропущен)."""
from __future__ import annotations

import re
import shutil

import pandas as pd
import pytest

from models_v2.gl3v.t1c10 import c10_report as RP, c10_spec as S, c10_text as TX

SRC = S.DOCS


@pytest.fixture
def tabs(tmp_path, monkeypatch):
    if not (SRC / "dev_variants.csv").exists():
        pytest.skip("таблиц цикла 10 нет")
    for f in list(SRC.glob("*.csv")) + list(SRC.glob("*.json")):
        shutil.copy(f, tmp_path / f.name)
    monkeypatch.setattr(S, "DOCS", tmp_path)
    assert RP.main(["--write"]) == 0
    return tmp_path


def test_check_ok_and_writes_nothing(tabs, capsys):
    before = {f.name: f.read_bytes() for f in tabs.iterdir()}
    assert RP.main(["--check"]) == 0
    assert {f.name: f.read_bytes() for f in tabs.iterdir()} == before


def test_unknown_flag_refused_without_write(tabs):
    before = {f.name: f.read_bytes() for f in tabs.iterdir()}
    assert RP.main(["--chek"]) == 2 and RP.main([]) == 2 and RP.main(["--write", "--check"]) == 2
    assert {f.name: f.read_bytes() for f in tabs.iterdir()} == before


def test_substituted_number_in_report_is_caught(tabs):
    f = tabs / "C10_DEV.md"
    t = f.read_text(encoding="utf-8")
    f.write_text(t.replace("0.5323", "0.5123", 1), encoding="utf-8")
    assert RP.main(["--check"]) == 1


def test_flipped_word_in_report_is_caught(tabs):
    f = tabs / "C10_DEV.md"
    t = f.read_text(encoding="utf-8")
    f.write_text(t.replace("| да | да | да |", "| да | да | нет |", 1), encoding="utf-8")
    assert RP.main(["--check"]) == 1


def test_substituted_number_in_table_is_caught(tabs):
    d = pd.read_csv(tabs / "dev_simp.csv")
    d.loc[0, "m17_simple"] += 0.01
    d.to_csv(tabs / "dev_simp.csv", index=False)
    assert RP.main(["--check"]) == 1


def test_sign_of_loss_in_table_is_caught(tabs):
    d = pd.read_csv(tabs / "dev_simp.csv")
    d["loss_pct"] = -d["loss_pct"]
    d.to_csv(tabs / "dev_simp.csv", index=False)
    assert RP.main(["--check"]) == 1


def test_full_report_has_goal_flag_from_table(tabs):
    if not (tabs / "C10_FULL.md").exists():
        pytest.skip("full не считался")
    d = pd.read_csv(tabs / "full_simp_rows.csv")
    d["goal_met"] = ~d["goal_met"]
    d.to_csv(tabs / "full_simp_rows.csv", index=False)
    assert RP.main(["--check"]) == 1


def test_generator_has_no_typed_results():
    """В тексте генератора нет вписанных чисел результатов (4+ значащих цифр после запятой) и нет обращения к живому реестру или FIX."""
    src = open(TX.__file__, encoding="utf-8").read()
    assert "reestr" not in src and "REESTR" not in src
    assert not re.findall(r"(?<![\w.])0[.,]\d{3,}", src)
