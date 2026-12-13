"""Р9-OTD12: подложенные ошибки генераторов `otd` под R12 — каждая обязана ловиться (канон `proverka.md` п. 1, `mutations.md`).

Мутации: параметры UPR8 не из решения клетки; число гибрида не совпадает со строкой абляции; прежнее p читается из живого файла вместо git; закрытый R11 читает живые входы;
архив более нового выпуска становится входом закрытых отчётов. Тесты в сеть не ходят, боевые файлы не пишут.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.otd import build, harj, itog, otchet, r12res, t1  # noqa: E402
from models_v2.gl3v.otd.src import P, OtdError, Src  # noqa: E402

G = ROOT / P


@pytest.fixture(scope="module", autouse=True)
def r12_only():
    if not (G / "FIX/FIX_h1.json").is_file() or itog.release(Src(ROOT)) < 12:
        pytest.skip("выпуск R12 ещё не заморожен")
    if not (G / "OTCHET_R12.md").is_file():
        pytest.skip("OTCHET_R12.md ещё не записан")


def test_mutation_upr8_params_not_from_decisions_is_caught(monkeypatch):
    """R13: параметры `UPR8.HJ22.N1` читаются из строки SLOZHNOST_V2 (там же 20, как в решении клетки); мутант — другое число в этой строке."""
    real = Src.csv

    def bent(self, rel):
        rows = real(self, rel)
        if rel.endswith("SLOZHNOST_V2.csv"):
            rows = [dict(r, params=str(int(r["params"]) + 1)) if (r["h"], r["version"]) == ("22", "UPR8.HJ22.N1") else r for r in rows]
        return rows
    assert build.cmd_check(ROOT) == 0
    monkeypatch.setattr(Src, "csv", bent)
    assert build.cmd_check(ROOT) == 1  # таблица (д) расходится с пересборкой


def test_mutation_upr8_time_not_from_decisions_is_caught(monkeypatch):
    real = harj.upr8_steps

    def bent(src):
        d = real(src)
        d["UPR8.XG5.I5"] = {**d["UPR8.XG5.I5"], "cx": {**d["UPR8.XG5.I5"]["cx"], "fit_sec": 99.0}}
        return d
    monkeypatch.setattr(harj, "upr8_steps", bent)
    assert otchet.check_report(ROOT, 12, False) == 1  # время обучения (б) — из решения клетки


def test_mutation_hybrid_simple_number_differs_from_abl_table_is_caught(monkeypatch):
    real = Src.csv

    def bent(self, rel):
        rows = real(self, rel)
        if rel == t1.ABL_CSV:
            rows = [dict(r, m17_full="9.9" if (r["h"], r["id"]) == ("5", "HH_B") else r["m17_full"]) for r in rows]
        return rows
    monkeypatch.setattr(Src, "csv", bent)
    with pytest.raises(OtdError, match="не совпадает со строкой ABL_TABLE.csv"):
        t1.build(Src(ROOT))


def test_mutation_hybrid_simple_not_a_candidate_in_abl_md_is_caught(monkeypatch):
    real = Src.lines

    def bent(self, rel):
        lines = real(self, rel)
        if rel == t1.ABL_MD:
            lines = [ln.replace("HH_B, HH_D", "HH_D") for ln in lines]
        return lines
    monkeypatch.setattr(Src, "lines", bent)
    with pytest.raises(OtdError, match="не назван кандидатом"):
        t1.build(Src(ROOT))


def test_mutation_old_p_from_live_file_instead_of_git_is_caught(monkeypatch):
    src = Src(ROOT)
    good = r12res.znach_harj22(src, 12)
    live = (G / "STAT/R11_ZNACH.csv").read_text(encoding="utf-8")
    monkeypatch.setattr(Src, "git_text", lambda self, rev, rel: live)
    bad = r12res.znach_harj22(Src(ROOT), 12)
    assert good.rows != bad.rows  # «до» из живого файла совпало бы с «после» — смена базы не видна
    assert all(r[6].split(" → ")[0] == r[6].split(" → ")[1] for r in bad.rows)
    assert any(r[6].split(" → ")[0] != r[6].split(" → ")[1] for r in good.rows)


def test_mutation_git_commit_missing_is_refused():
    with pytest.raises(OtdError, match="нет файла"):
        Src(ROOT).git_text("0" * 8, P + "STAT/R11_ZNACH.csv")


def test_mutation_closed_r11_reads_live_inputs_is_caught(monkeypatch):
    assert otchet.check_report(ROOT, 11, True) == 0
    real = Src.real
    monkeypatch.setattr(Src, "real", lambda self, rel: rel if rel.endswith("STAT/R11_ZNACH.csv") else real(self, rel))
    assert otchet.check_report(ROOT, 11, True) == 1  # живой R11_ZNACH — числа R12, закрытый отчёт краснеет


def _archive_of_release(h: int, rel: int) -> str:
    """Имя архива FIX_h{h}_*.json, у которого поле `release` равно rel (имя = коммит выпуска, см. манифесты архива)."""
    names = [p.name for p in sorted((G / "FIX/arhiv").glob(f"FIX_h{h}_*.json"))
             if json.loads(p.read_text(encoding="utf-8")).get("release") == rel]
    assert len(names) == 1, names
    return names[0]


def test_mutation_newer_archive_becomes_input_of_closed_reports_is_caught(monkeypatch):
    newer = _archive_of_release(1, 11)
    assert (G / "FIX/arhiv" / newer).is_file()
    for rel in (10, 11):
        doc = otchet.build(Src(ROOT, closed=rel))
        assert not any(newer in k and rel == 10 for k in doc.used)  # архив R11 входом закрытого R10 не становится
    real = Path.read_text

    def no_release(self, *a, **k):
        t = real(self, *a, **k)
        return t.replace('"release": 11', '"release": 0') if "arhiv/FIX_h" in str(self) else t
    monkeypatch.setattr(Path, "read_text", no_release)
    assert otchet.check_report(ROOT, 10, True) == 1  # без пропуска более новых архивов шапка закрытого отчёта меняется
