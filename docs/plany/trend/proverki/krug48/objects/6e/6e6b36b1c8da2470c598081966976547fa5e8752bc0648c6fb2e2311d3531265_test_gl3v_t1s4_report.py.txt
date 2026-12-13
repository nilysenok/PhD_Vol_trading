"""T1S4 (G5): отчёты — генератор совпадает с файлами и ничего не пишет в `--check`; живых реестра и FIX генератор не читает; подмена числа и рекомендация без параметров ловятся;
HAR-RV всегда подписан «контроль, не замена»; неизвестный флаг — отказ без записи."""
from __future__ import annotations

import json
import shutil

import pytest

from models_v2.gl3v.t1s4 import s4_report as R, s4_spec as S, s4_specdoc as SD


def need_files():
    if not (S.DOCS / "decision.json").exists():
        pytest.skip("отчётов ещё нет (до счёта)")


def mtimes() -> dict:
    return {p.name: p.stat().st_mtime_ns for p in S.DOCS.iterdir() if p.is_file()}


def test_check_matches_and_writes_nothing(capsys):
    need_files()
    before = mtimes()
    assert R.main(["--check"]) == 0 and "OK" in capsys.readouterr().out
    assert mtimes() == before


def test_unknown_flag_refuses_without_write(capsys):
    need_files()
    before = mtimes()
    assert R.main(["--chek"]) == 2 and R.main([]) == 2 and R.main(["--help"]) == 2 and R.main(["--check", "--write"]) == 2
    assert mtimes() == before


def test_generator_does_not_read_live_registry_fix_or_code():
    """Класс № 178: отчёт закрытого этапа строится только из файлов каталога."""
    for mod in (R, SD):
        src = open(mod.__file__, encoding="utf-8").read()
        assert "reestr" not in src and "stat import" not in src and "SS." not in src, mod.__name__


def copy_dir(tmp_path, monkeypatch):
    need_files()
    d = tmp_path / "S4"
    shutil.copytree(S.DOCS, d, ignore=shutil.ignore_patterns("zapusk_*"))
    for m in (S, R.S, SD.S):
        monkeypatch.setattr(m, "DOCS", d, raising=False)
    monkeypatch.setattr(SD, "REFS", d / "spec_refs.json")
    return d


def test_substituted_number_in_decision_is_caught(tmp_path, monkeypatch, capsys):
    d = copy_dir(tmp_path, monkeypatch)
    assert R.main(["--check"]) == 0
    dec = json.loads((d / "decision.json").read_text(encoding="utf-8"))
    dec["h1"]["steps"][0]["loss_pct"] += 0.01
    (d / "decision.json").write_text(json.dumps(dec, indent=1, ensure_ascii=False), encoding="utf-8")
    assert R.main(["--check"]) == 1 and "S4_DEV.md" in capsys.readouterr().out


def test_substituted_number_in_text_is_caught(tmp_path, monkeypatch):
    d = copy_dir(tmp_path, monkeypatch)
    t = (d / "SPEC_MIN.md").read_text(encoding="utf-8")
    (d / "SPEC_MIN.md").write_text(t.replace("**26**", "**25**", 1), encoding="utf-8")
    assert R.main(["--check"]) == 1


def test_harrv_rows_always_marked_control_and_not_in_recommendation():
    need_files()
    text = (S.DOCS / "S4_DEV.md").read_text(encoding="utf-8") + (S.DOCS / "S4_FULL.md").read_text(encoding="utf-8")
    rows = [x for x in text.splitlines() if x.startswith("|") and any(f"| {c} |" in x for cs in S.CONTROLS.values() for c in cs)]
    assert rows and all("контроль, не замена" in x for x in rows)
    dec = json.loads((S.DOCS / "decision.json").read_text(encoding="utf-8"))
    for h in S.HS:
        r = dec[f"h{h}"]["recommended"]
        assert r["cand"] not in sum(S.CONTROLS.values(), ()) and (r.get("exact") or r["jump"]), "HAR-RV подменяет HAR-J"


def test_mutant_recommendation_without_params_line_is_caught(tmp_path, monkeypatch):
    d = copy_dir(tmp_path, monkeypatch)
    t = (d / "SPEC_MIN.md").read_text(encoding="utf-8")
    assert "| параметров |" in t
    (d / "SPEC_MIN.md").write_text("\n".join(x for x in t.splitlines() if not x.startswith("| параметров |")), encoding="utf-8")
    assert R.main(["--check"]) == 1


def test_spec_refs_lines_match_code():
    need_files()
    refs = json.loads((S.DOCS / "spec_refs.json").read_text(encoding="utf-8"))["lines"]
    assert refs == SD.find_lines(), "строки определений сместились: --write"
