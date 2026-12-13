"""S-IV-DOC (Ж-266/Ж-267), тестировщик: отчёт `S_IV_REPORT.md` собирается только из таблиц `S_IV_*.csv`; `iv_doc.check` обязан вернуть непустой список на каждом мутанте.
Мутации — на копиях в tmp; боевые файлы только читаются. Изоляция правил отчёта от пересборки: `D.current` подменяется так, чтобы отчёт «совпадал с пересборкой»."""
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from models_v2.s18 import iv_doc as D
from models_v2.s18 import iv_eval as E

REP, CKPT = E.REP, E.CKPT
FILES = list(E.OUTS) + [E.REPORT]
ROOT = E.ROOT


@pytest.fixture
def cp(tmp_path):
    for n in FILES:
        shutil.copy(REP / n, tmp_path / n)
    shutil.copy(CKPT, tmp_path / "CHECKPOINT.json")
    return tmp_path, tmp_path / "CHECKPOINT.json"


def sha_all(d: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.iterdir()) if p.is_file()}


def edit(p: Path, f) -> None:
    old = p.read_text(encoding="utf-8")
    new = f(old)
    assert new != old, "мутация не применилась к %s" % p.name
    p.write_text(new, encoding="utf-8")


def flags(d, ck) -> list:
    try:
        return D.check(d, ck)
    except (SystemExit, AssertionError, ValueError, KeyError) as e:
        return ["отказ: %r" % (e,)]


def resync(d, ck) -> None:
    """sha таблиц в ключе S.IV.eval копии = sha мутированных файлов (согласованная подмена, № 182 б)."""
    j = json.loads(ck.read_text(encoding="utf-8"))
    j[E.KEY]["outputs"] = {n: hashlib.sha256((d / n).read_bytes()).hexdigest() for n in E.OUTS}
    ck.write_text(json.dumps(j, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")


def rebuild(d, ck) -> None:
    try:
        (d / E.REPORT).write_text(D.current(d, ck), encoding="utf-8")
    except (SystemExit, AssertionError, ValueError, KeyError):
        pass                                                      # генератор сам отказался собирать — мутант пойман


def isolate(monkeypatch, d, f) -> None:
    """Отчёт мутирован f, а пересборка «возвращает» тот же текст: ловить обязаны правила отчёта, не сравнение с пересборкой."""
    edit(d / E.REPORT, f)
    txt = (d / E.REPORT).read_text(encoding="utf-8")
    monkeypatch.setattr(D, "current", lambda *a, **k: txt)


def test_real_copy_is_clean_and_check_reads_only(cp, monkeypatch):
    d, ck = cp
    h0 = sha_all(d)

    def no_write(*a, **k):
        raise AssertionError("запись в режиме --check (№ 123)")
    monkeypatch.setattr(Path, "write_text", no_write)
    monkeypatch.setattr(Path, "write_bytes", no_write)
    assert D.check(d, ck) == []
    monkeypatch.undo()
    assert sha_all(d) == h0


def test_mut_check_that_writes_is_caught_by_the_read_only_spy(cp, monkeypatch):
    d, ck = cp
    orig = D.check

    def writing_check(rep, ckpt):
        (rep / E.REPORT).write_text("x", encoding="utf-8")
        return orig(rep, ckpt)

    def no_write(*a, **k):
        raise AssertionError("запись в режиме --check")
    monkeypatch.setattr(Path, "write_text", no_write)
    with pytest.raises(AssertionError):
        writing_check(d, ck)


def test_cli_check_on_real_files_ok_and_changes_nothing():
    h0 = sha_all(REP)
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.iv_doc", "--check"], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "ok" in r.stdout, r.stdout + r.stderr
    assert sha_all(REP) == h0


def test_report_equals_rebuild_and_first_line_is_mark(cp):
    d, ck = cp
    txt = (d / E.REPORT).read_text(encoding="utf-8")
    assert txt == D.current(d, ck) and txt.startswith("# " + E.MARK + "\n")


def test_mut_substituted_number_in_report_and_csv_caught(cp):
    d, ck = cp
    edit(d / E.REPORT, lambda s: re.sub(r"\b0\.2\d{5}\b", lambda m: "%.6f" % (float(m.group()) + 1e-6), s, count=1))
    assert flags(d, ck)
    shutil.copy(REP / E.REPORT, d / E.REPORT)
    edit(d / "S_IV_TABLE.csv", lambda s: re.sub(r"(?m)^(main,S-IV,\d+,[^,]+,[^,]+,)([0-9.]+)", lambda m: m.group(1) + "%.12g" % (float(m.group(2)) + 1e-4), s, count=1))
    assert flags(d, ck)
    shutil.copy(REP / "S_IV_TABLE.csv", d / "S_IV_TABLE.csv")
    edit(d / "S_IV_YEARS.csv", lambda s: re.sub(r"(?m)^(S-IV,S-RCK,period,2019,\d+,)([0-9.]+)", lambda m: m.group(1) + "%.12g" % (float(m.group(2)) + 1e-3), s, count=1))
    assert flags(d, ck)


def test_mut_number_substituted_in_csv_with_resynced_sha_caught(cp):
    d, ck = cp
    edit(d / "S_IV_STATS.csv", lambda s: re.sub(r"(?m)^(main,M,S-IV\|S-RCK,S-IV,S-RCK,\d+,[^,]+,[^,]+,\d+,[^,]+,[^,]+,)([0-9.]+)", lambda m: m.group(1) + "%.12g" % (float(m.group(2)) + 0.5), s, count=1))
    resync(d, ck)
    rebuild(d, ck)
    assert flags(d, ck)                                           # Δ в таблице ≠ пересчёту из рядов


def test_mut_flipped_better_worse_in_report_caught(cp, monkeypatch):
    d, ck = cp
    assert "численно не лучше" in (d / E.REPORT).read_text(encoding="utf-8")
    edit(d / E.REPORT, lambda s: s.replace("численно не лучше", "численно лучше", 1))
    assert flags(d, ck)
    shutil.copy(REP / E.REPORT, d / E.REPORT)
    isolate(monkeypatch, d, lambda s: s.replace("численно не лучше", "численно лучше", 1))
    assert flags(d, ck)                                           # Δ ≥ 0 названо «лучше» (№ 140)
    monkeypatch.undo()
    shutil.copy(REP / E.REPORT, d / E.REPORT)
    isolate(monkeypatch, d, lambda s: s.replace("не подтверждено", "подтверждено", 1))
    assert flags(d, ck)                                           # «подтверждено» при p ≥ 0,05 (№ 158)


@pytest.mark.parametrize("old,new", [
    ("численно не лучше S-RCK; не подтверждено", "лучше S-RCK; подтверждено"),
    ("численно не лучше S-RCK; не подтверждено", "численно лучше S-RCK; не подтверждено"),
])
def test_mut_verdict_inconsistent_with_delta_and_p_at_consistent_sha_caught(cp, old, new):
    d, ck = cp
    edit(d / "S_IV_STATS.csv", lambda s: s.replace(old, new, 1))   # первая главная строка: S-IV к S-RCK, Δ = +0,4021 %, p = 1
    resync(d, ck)
    rebuild(d, ck)
    assert flags(d, ck)                                           # вердикт сверяется с Δ и p, а не только с sha (№ 182 б, IV-M15)


def test_mut_decision_code_changed_at_consistent_sha_caught(cp):
    d, ck = cp
    edit(d / "S_IV_DEC.csv", lambda s: s.replace("IV-DEC-5", "IV-DEC-1"))
    resync(d, ck)
    rebuild(d, ck)
    assert flags(d, ck)


@pytest.mark.parametrize("bad", ["Параметры восстановлены.", "Результат надёжно подтверждён.", "Получено независимое подтверждение.", "Механизм проверен.", "Ряды эквивалентно близки при p = 0,3."])
def test_mut_forbidden_words_without_negation_caught(cp, monkeypatch, bad):
    d, ck = cp
    isolate(monkeypatch, d, lambda s: s + "\n" + bad + "\n")
    assert flags(d, ck)


def test_forbidden_words_with_negation_pass(cp, monkeypatch):
    d, ck = cp
    isolate(monkeypatch, d, lambda s: s + "\nПараметры не восстанавливаются; это не независимое подтверждение; механизм не проверен; не надёжно.\n")
    assert flags(d, ck) == []


def test_mut_first_line_missing_or_changed_caught(cp, monkeypatch):
    d, ck = cp
    isolate(monkeypatch, d, lambda s: s.split("\n", 1)[1])
    assert flags(d, ck)
    monkeypatch.undo()
    shutil.copy(REP / E.REPORT, d / E.REPORT)
    isolate(monkeypatch, d, lambda s: s.replace("не независимое подтверждение", "независимое подтверждение", 1))
    assert flags(d, ck)


def _sections(txt):
    parts = re.split(r"(?m)^(?=## )", txt)
    idx = {}
    for i, p in enumerate(parts):
        h = p.split("\n", 1)[0].lower()
        for k, w in (("abs", "абсолют"), ("add", "добавоч"), ("unc", "неопределённ")):
            if w in h and k not in idx:
                idx[k] = i
    return parts, idx


def test_section_order_absolute_then_additive_then_uncertainty(cp):
    d, ck = cp
    parts, idx = _sections((d / E.REPORT).read_text(encoding="utf-8"))
    assert set(idx) == {"abs", "add", "unc"} and idx["abs"] < idx["add"] < idx["unc"]


def test_mut_section_order_swapped_caught(cp, monkeypatch):
    d, ck = cp
    parts, idx = _sections((d / E.REPORT).read_text(encoding="utf-8"))
    a, b = idx["abs"], idx["add"]

    def swap(s):
        p = re.split(r"(?m)^(?=## )", s)
        p[a], p[b] = p[b], p[a]
        return "".join(p)
    isolate(monkeypatch, d, swap)
    assert flags(d, ck)
    monkeypatch.undo()
    shutil.copy(REP / E.REPORT, d / E.REPORT)

    def to_end(s):
        p = re.split(r"(?m)^(?=## )", s)
        return "".join(p[:a] + p[a + 1:] + [p[a]])
    isolate(monkeypatch, d, to_end)
    assert flags(d, ck)
