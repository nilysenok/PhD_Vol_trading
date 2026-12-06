"""HARJ-CENTR: командная строка. Неизвестный флаг и режим «показать без записи» — код 2 и ничего не записано; отказ — код 1 с текстом «отказ: …» без трассировки; `--check` без регистрации — код 1; список команд в справке — ровно из задания."""
from __future__ import annotations

from models_v2.gl3v.harj_centr import ct_komanda as KM, ct_reestr as RE, ct_spec as S
from tests.test_gl3v_harj_centr_kit import make_circle


def test_unknown_flags_refused_without_writing(tmp_path, monkeypatch, capsys):
    make_circle(monkeypatch, tmp_path)
    for argv in (["--krug", "12", "--show"], ["--krug", "12", "--dry"], ["--krug", "x", "--all"], ["--krug", "12"], [], ["--all"], ["--krug", "12", "--all", "--no-reg"]):
        assert KM.main(argv) == 2, argv
    assert RE.read() == [] and not (S.DOCS / "SCHET.json").exists() and "использование" in capsys.readouterr().err


def test_refusal_is_code_1_with_message(tmp_path, monkeypatch, capsys):
    make_circle(monkeypatch, tmp_path, commit=False)
    assert KM.main(["--krug", "12", "--reg"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("отказ:") and "Traceback" not in err and RE.read() == []
    assert KM.main(["--krug", "12", "--all"]) == 1 and RE.read() == []  # счёт без регистрации невозможен
    assert KM.main(["--krug", "12", "--check"]) == 1


def test_usage_lists_all_commands():
    for word in ("--kletki", "--reg", "--all", "--check", "--sosedi", "--period-b"):
        assert word in KM.USAGE
