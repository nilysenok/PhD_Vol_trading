"""S-TA-DOC, тестировщик: мутации текста отчёта (TA-M15 изолированно: `current` возвращает мутированный текст, ловить обязаны правила отчёта),
первая строка (разд. 6.5), ответ 1 не из `AMD_REPORT.md`, запрещённые формулировки, `--check` пишет (TA-M10, № 123). Только копии в tmp_path."""
from pathlib import Path

import pytest

from models_v2.s18 import ta_doc as D
from tests import s18_ta_doc_helpers as H
from tests.s18_ta_doc_mut_helpers import cp, flags, isolate  # noqa: F401  (cp — фикстура)


def test_mut_better_at_delta_nonneg_isolated_caught(cp, monkeypatch):
    rep, ck = cp
    isolate(monkeypatch, rep, lambda s: s.replace("численно не лучше S-RCK; не подтверждено", "лучше S-RCK; подтверждено", 1))
    assert flags(rep, ck)


def test_mut_numerically_better_at_delta_nonneg_isolated_caught(cp, monkeypatch):
    rep, ck = cp
    isolate(monkeypatch, rep, lambda s: s.replace("численно не лучше S-RCK", "численно лучше S-RCK", 1))
    assert flags(rep, ck)


def test_mut_confirmed_at_p_ge_005_isolated_caught(cp, monkeypatch):
    rep, ck = cp
    isolate(monkeypatch, rep, lambda s: s.replace("численно лучше S-TAX; не подтверждено", "лучше S-TAX; подтверждено", 1))
    assert flags(rep, ck)                                         # p Холма 1, p SPA 0,18 (TA-M15)


def test_mut_not_confirmed_dropped_isolated_caught(cp, monkeypatch):
    rep, ck = cp
    isolate(monkeypatch, rep, lambda s: s.replace("; не подтверждено", "", 1))
    assert flags(rep, ck)


def test_mut_answer_yes_in_line_with_dec5_isolated_caught(cp, monkeypatch):
    rep, ck = cp
    isolate(monkeypatch, rep, lambda s: s.replace("нет — TA-DEC-5", "да — TA-DEC-5", 1))
    assert flags(rep, ck)


def test_mut_answer_yes_with_dec1_label_isolated_caught(cp, monkeypatch):
    rep, ck = cp
    isolate(monkeypatch, rep, lambda s: s.replace("нет — TA-DEC-5", "да — TA-DEC-1", 1))
    assert flags(rep, ck)


def test_mut_first_line_missing_or_changed_caught(cp, monkeypatch):
    rep, ck = cp
    clean = (rep / H.REPORT).read_text(encoding="utf-8")
    for f in (lambda s: s.split("\n", 1)[1], lambda s: s.replace("не независимое подтверждение", "независимое подтверждение", 1), lambda s: s.replace("N3.6, S-RCK, S-RCD", "N3.6", 1)):
        (rep / H.REPORT).write_text(clean, encoding="utf-8")
        isolate(monkeypatch, rep, f)
        assert flags(rep, ck)
        monkeypatch.undo()


def test_mut_amd_answer_changed_in_source_caught(cp):
    rep, ck = cp
    H.edit(rep / "AMD_REPORT.md", lambda s: s.replace("119 %", "129 %", 1))
    assert flags(rep, ck)                                         # ответ 1 берётся из первой строки AMD_REPORT.md, а не вписан


def test_mut_amd_answer_replaced_in_report_isolated_caught(cp, monkeypatch):
    rep, ck = cp
    isolate(monkeypatch, rep, lambda s: s.replace("регуляризация λ", "признаки", 1))
    assert flags(rep, ck)


def test_mut_amd_answer_line_removed_isolated_caught(cp, monkeypatch):
    rep, ck = cp
    isolate(monkeypatch, rep, lambda s: "\n".join(x for x in s.split("\n") if "что подавляло эффект" not in x))
    assert flags(rep, ck)


@pytest.mark.parametrize("bad", ["Результаты эквивалентны при p = 0,3.", "Получено независимое подтверждение.", "S-TA полезен, потому что меняет α и π.", "S-RCK заменяется на S-TA."])
def test_mut_forbidden_claims_caught(cp, monkeypatch, bad):
    rep, ck = cp
    isolate(monkeypatch, rep, lambda s: s + "\n" + bad + "\n")
    assert flags(rep, ck)


def test_mut_writing_check_is_caught_by_read_only_spy_and_hash(cp, monkeypatch):
    """Мутант: чтение внутри `check` (`load`) пишет файл. Тот же способ проверки, что в test_s18_ta_doc.py, обязан упасть на настоящем `D.check`."""
    rep, ck = cp
    h0 = (H.sha_all(rep), H.sha_file(ck))
    orig = D.load

    def writing_load(r, c, *a, **k):
        (Path(r) / "STRAY.txt").write_text("x", encoding="utf-8")
        return orig(r, c, *a, **k)
    monkeypatch.setattr(D, "load", writing_load)
    D.check(rep, ck)
    assert (H.sha_all(rep), H.sha_file(ck)) != h0                 # хэш-проверка видит запись
    (rep / "STRAY.txt").unlink()

    def no_write(*a, **k):
        raise AssertionError("запись в режиме --check")
    monkeypatch.setattr(Path, "write_text", no_write)
    with pytest.raises(AssertionError):
        D.check(rep, ck)                                          # шпион записи видит её же
