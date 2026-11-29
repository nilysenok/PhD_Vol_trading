"""T2S4: отчёт — `--check` ловит подмену числа и ничего не пишет; неизвестный флаг — rc 2 без записи; N по строкам своего цикла (№ 178/215); вердикт (42)."""
from __future__ import annotations

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import report


def _d(loss, up, ok):
    return {"accepted": ok, "ni": {"loss_pct": loss, "upper90_pct": up, "cond_a": loss <= 0.5, "cond_b": up <= 1.0}}


def test_verdict_names_failed_condition():
    assert report.verdict(_d(-0.1, 0.3, True)) == "принята (а и б)"
    assert report.verdict(_d(0.6, 0.9, False)) == "не принята: (а) потеря > 0,5 %"
    assert report.verdict(_d(0.1, 4.4, False)) == "не принята: (б) верхняя граница > 1,0 %"
    v = report.verdict(_d(1.1, 2.0, False))
    assert "(а) потеря" in v and "(б) верхняя" in v


def test_check_catches_substituted_number_and_does_not_write(tmp_path, monkeypatch):
    p = tmp_path / "R.md"
    monkeypatch.setattr(report, "PATH", {"dev": p, "full": p})
    monkeypatch.setattr(report, "build", lambda scope: "М17 full 1.0494 при цели 1.100\n")
    assert report.check("full") == 1 and not p.exists()
    p.write_text("М17 full 1.0494 при цели 1.100\n")
    assert report.check("full") == 0
    p.write_text("М17 full 1.0594 при цели 1.100\n")  # подменённое число
    assert report.check("full") == 1 and p.read_text() == "М17 full 1.0594 при цели 1.100\n"


def test_cli_unknown_flag_refuses_without_write(tmp_path, monkeypatch):
    p = tmp_path / "R.md"
    monkeypatch.setattr(report, "PATH", {"dev": p, "full": p})
    for a in (["--help"], ["--chek", "dev"], ["--write"], ["--write", "x"]):
        assert report.main(a) == 2 and not p.exists()


def test_check_mode_writes_nothing_mutation_write_in_check_is_caught(tmp_path, monkeypatch):
    """Мутант «--check пишет»: версия main, пишущая файл в режиме --check, обнаруживается сверкой содержимого и времени файла до/после."""
    p = tmp_path / "R.md"
    p.write_text("старое\n")
    monkeypatch.setattr(report, "PATH", {"dev": p, "full": p})
    monkeypatch.setattr(report, "build", lambda scope: "новое\n")
    st0 = (p.read_text(), p.stat().st_mtime_ns)
    assert report.main(["--check", "dev"]) == 1
    assert (p.read_text(), p.stat().st_mtime_ns) == st0

    def bad_main(a):  # мутант
        p.write_text(report.build("dev"))
        return 1
    bad_main(["--check", "dev"])
    assert (p.read_text(), p.stat().st_mtime_ns) != st0


def test_counts_use_only_own_cycle_rows(monkeypatch):
    rows = [{"id": "T2S4.D3", "kind": "reg"}, {"id": "T2S4.D3", "kind": "res"}, {"id": "T2S2.K3", "kind": "reg"}, {"id": "T1S4.h1.R1", "kind": "reg"}]
    monkeypatch.setattr(reestr, "read", lambda *a, **k: rows)
    assert report.counts() == (1, 1)  # чужие строки реестра (мутант «N всей программы») не входят


def test_inputs_sha_changes_when_a_series_changes(tmp_path, monkeypatch):
    from models_v2.gl3v.t2s4 import spec as S
    monkeypatch.setattr(S, "OUT", tmp_path)
    monkeypatch.setattr(S, "BASE_FILES", [])
    monkeypatch.setattr(S, "DECISIONS", tmp_path / "d.json")
    (tmp_path / "D3_h22_s42.parquet").write_bytes(b"a")
    a = report.inputs_sha()
    (tmp_path / "D3_h22_s42.parquet").write_bytes(b"b")
    assert report.inputs_sha() != a
