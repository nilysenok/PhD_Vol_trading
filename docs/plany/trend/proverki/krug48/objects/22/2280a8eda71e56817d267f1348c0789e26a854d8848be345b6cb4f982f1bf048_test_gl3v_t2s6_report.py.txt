"""T2S6: отчёты S6_DEV/S6_FULL/S6_DX — генератор, `--check` только читает, подмена числа ловится, sha кода — из записи расчёта (№ 230 а), закрытый отчёт не зависит от чужих записей реестра (№ 178/215)."""
from __future__ import annotations

import hashlib
import re
import shutil

import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s6 import dx, dxrep, report, spec as S, ustoj

SCOPES = ("dev", "full", "dx")


def sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture
def tmpreg(tmp_path, monkeypatch):
    """Копия боевого реестра: чтение и запись только в неё."""
    p = tmp_path / "R.csv"
    shutil.copy(reestr.REESTR, p)
    read0, reg0 = reestr.read, reestr.register
    monkeypatch.setattr(reestr, "read", lambda *a, **k: read0(p))
    monkeypatch.setattr(reestr, "register", lambda *a, **k: reg0(*a, path=p, **k))
    return p


@pytest.mark.parametrize("scope", SCOPES)
def test_check_reads_only_and_equals_rebuild(scope):
    before = {s: sha(report.PATH[s]) for s in SCOPES}
    assert report.main(["--check", scope]) == 0
    assert {s: sha(report.PATH[s]) for s in SCOPES} == before


def test_unknown_flags_refuse_without_write():
    before = {s: sha(report.PATH[s]) for s in SCOPES}
    for a in (["--help"], ["--chek", "dev"], ["--write"], ["--write", "x"], []):
        assert report.main(a) == 2
    assert {s: sha(report.PATH[s]) for s in SCOPES} == before


@pytest.mark.parametrize("scope", SCOPES)
def test_substituted_number_in_report_is_caught(scope, tmp_path, monkeypatch):
    p = tmp_path / "r.md"
    text = report.PATH[scope].read_text()
    m = re.search(r"\d\.\d{4}", text)
    p.write_text(text[:m.end() - 1] + str((int(text[m.end() - 1]) + 1) % 10) + text[m.end():])  # последняя цифра первого числа меняется
    monkeypatch.setitem(report.PATH, scope, p)
    assert report.main(["--check", scope]) == 1


def test_check_independent_of_other_teams_registry_rows(tmpreg):
    """Класс № 178/215: строки реестра чужих этапов отчёт закрытого этапа не меняют."""
    assert report.main(["--check", "full"]) == 0
    reestr.register("T9S9.X", "T9", "S9", "dev", "c" * 64, "p" * 64, "чужая запись", h=22)
    reestr.register("T2S5.Z", "T2", "S5", "dev", "c" * 64, "p" * 64, "соседний этап", h=22)
    assert all(report.main(["--check", s]) == 0 for s in SCOPES)


def test_code_line_comes_from_registry_record_not_current_code(tmpreg, monkeypatch):
    """№ 230 а: sha кода расчёта в отчёте — из записи реестра; смена текущего кода его не меняет."""
    line = report.code_line()
    assert "`Z10` " in line and "`CARD`" not in line
    monkeypatch.setattr(type(S.C), "code_sha", lambda self: "z" * 64)
    assert report.code_line() == line
    rows = {r["id"]: r for r in reestr.read() if r["kind"] == "reg"}
    assert rows["T2S6.Z10"]["code_sha"][:10] in line


def test_pareto_known_answer():
    rows = {"a": (0.50, 400), "b": (0.50, 300), "c": (0.60, 100), "d": (0.60, 200), "e": (0.40, 500)}
    assert report.pareto(rows) == {"b", "c", "e"}  # a доминирует b; d доминирует c


def test_recommended_sentence_matches_leaves_and_losses_of_tables():
    full = report.PATH["full"].read_text()
    t = ustoj.table()
    assert f"против {t.loc['REC', 'u1']:.3f}" in full  # u1 действующей из файла показателей
    dev = report.PATH["dev"].read_text()
    for k, row in t.iterrows():
        assert f"{row['u1']:.3f}" in dev


def test_dx_findings_numbers_are_from_tables_and_sd_known():
    d1 = pd.read_csv(dx.PATH["DX1_seeds"])
    kc = d1[(d1["spec"] == "Kc") & ~d1["seed"].isin(["mean3", "mean20"])]
    assert len(kc) == 20
    text = "\n".join(dxrep.findings())
    assert f"{kc['m17_full'].std(ddof=1):.5f}" in text and f"{kc['m17_full'].max():.4f}" in text


def test_dx_contributions_sum_to_m17_full():
    """Тождество DX2: вклады лет в М17 full дают М17 full (потеря года 2022 — половина)."""
    d2 = pd.read_csv(dx.PATH["DX2_years"])
    d1 = pd.read_csv(dx.PATH["DX1_seeds"])
    m20 = float(d1[(d1["spec"] == "Kc") & (d1["seed"] == "mean20")]["m17_full"].iloc[0])
    assert d2["contribution_to_m17_full"].sum() == pytest.approx(m20, rel=1e-9)


def test_no_manual_numbers_in_generators():
    """Числа отчётов — из таблиц и реестра: в генераторах нет вписанных значений М17 (№ 125)."""
    for m in (report, dxrep):
        src = open(m.__file__).read()
        assert not re.findall(r"\b[01]\.\d{4}\b", re.sub(r"\{[^}]*\}", "", src)), m.__name__
