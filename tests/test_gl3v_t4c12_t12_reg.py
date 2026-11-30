"""Р7-T12 (пробелы мутантов C12, VERIFY_C12 разд. 3): M15c — дубли пар в списке регистрации отказаны; M16a — N программы в отчёте по положению последней регистрации цикла, а не по концу реестра
(класс № 178/215); M16b — `--check` (отчёт и бегун) не пишет и не трогает файлы, даже тем же содержимым (mtime, inode).
Мутант = исходный текст боевой функции с одной заменой (`gl3v_t4c12_t12_lib.mutant`), подставленный в память; тест на честном пути проходит, на мутанте падает. Реестр и каталоги — в tmp_path,
боевой реестр не пишется (заглушка `no_real_registry_writes`)."""
from __future__ import annotations

import pytest
from gl3v_t4c12_t12_lib import age, mutant, stamp

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c12 import ladder12 as LD, reg12 as RG, rep12 as RP, run12 as RUN
from tests.gl3v_t4c9_helpers import SHA, no_real_registry_writes  # noqa: F401
from tests.gl3v_t4c12_helpers import frame5

pytestmark = pytest.mark.usefixtures("no_real_registry_writes")
QUIET = lambda *_: None  # noqa: E731


# ---------- M15c: дубли пар ----------
def _dup_refused(tmp_path):
    p = LD.all_registered()[0]
    with pytest.raises(RG.Refusal, match="дубл"):
        RG.register(tmp_path / "REESTR.csv", dry=True, pairs=[p, p])                                   # одна и та же пара дважды — отказ до всякой записи
    assert not (tmp_path / "REESTR.csv").exists()


def test_m15c_duplicate_pairs_refused_before_any_write(tmp_path):
    _dup_refused(tmp_path)


def test_m15c_mutant_duplicate_check_removed_is_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(RG, "_check", mutant(RG._check, "if len(set(pairs)) != len(pairs):", "if False:"))
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):                                  # мутант принял дубль — тест отказа это ловит
        _dup_refused(tmp_path)


# ---------- M16a: N программы по положению регистрации цикла ----------
def _later_rows(path):
    reestr.register("T4C13H1.X1", "T4", "C13", "dev", *SHA, "позднее: другой цикл", path, h=1)
    reestr.register("T4C13H5.X2", "T4", "C13", "dev", *SHA, "позднее: другой цикл", path, h=5)
    reestr.register("T4C12H5.LATER", "T4", "C12", "full", *SHA, "позднее: full", path, h=5)
    reestr.register("T4C14H22.X3", "T4", "C14", "full", *SHA, "позднее: другой цикл", path, h=22)


def _n_program_property(tmp_path):
    path = tmp_path / "REESTR.csv"
    RG.register(path, dry=False)                                                                       # 16 пар dev цикла 12
    before = RP.n_cycle(path)
    assert before["программа"] == 16 + reestr.n_prior() and before["N"] == 13 and before["всего"] == 16
    _later_rows(path)                                                                                  # строки следующих листов — ПОСЛЕ последней регистрации цикла
    after = RP.n_cycle(path)
    assert after == before, f"N программы изменился от хвоста реестра: {before['программа']} → {after['программа']}"   # закрытый отчёт цикла от хвоста реестра не зависит (№ 178/215)


def test_m16a_n_program_by_position_of_last_registration(tmp_path):
    _n_program_property(tmp_path)


def test_m16a_mutant_n_program_over_whole_registry_is_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(RP, "n_cycle", mutant(RP.n_cycle, "rows[: own[-1] + 1]", "rows"))
    with pytest.raises(AssertionError, match="от хвоста реестра: 36697 → 36701|от хвоста реестра"):   # мутант видит четыре чужие строки: N программы +4
        _n_program_property(tmp_path)


# ---------- M16b: --check не пишет ----------
def _check_property(tmp_path, monkeypatch):
    """`rep12 --check dev` на каталоге с одним файлом (то же содержимое) и одним отсутствующим: отказ, отсутствующий файл не создан, имеющийся не тронут (mtime, inode, байты)."""
    doc = tmp_path / "C12"
    doc.mkdir()
    (doc / "A.md").write_text("текст\n", encoding="utf-8")
    snap = age([doc / "A.md"])
    monkeypatch.setattr(RP, "DOC", doc)
    monkeypatch.setattr(RP, "outputs", lambda *a, **k: {"A.md": "текст\n", "B.csv": "x\n"})
    with pytest.raises(SystemExit, match="расхождение"):                                               # B.csv нет — в режиме проверки это расхождение, не повод создавать файл
        RP.main(["--check", "dev"])
    assert not (doc / "B.csv").exists()
    assert stamp(doc / "A.md") == snap[str(doc / "A.md")]


def test_m16b_report_check_writes_nothing(tmp_path, monkeypatch):
    _check_property(tmp_path, monkeypatch)


@pytest.mark.parametrize("old, new", [("bad = R9.sync(out, chk, DOC)", "bad = R9.sync(out, False, DOC)")])
def test_m16b_mutant_report_check_writes_is_caught(tmp_path, monkeypatch, old, new):
    monkeypatch.setattr(RP, "main", mutant(RP.main, old, new))
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):                                  # мутант создал B.csv и сказал «ok»: расхождения нет
        _check_property(tmp_path, monkeypatch)


def _same_content_property(tmp_path, monkeypatch):
    """Файл совпал с пересборкой: `rep12 --check dev` ничего не меняет (mtime, inode, байты) и завершается без отказа."""
    doc = tmp_path / "C12"
    doc.mkdir()
    (doc / "A.md").write_text("текст\n", encoding="utf-8")
    snap = age([doc / "A.md"])
    monkeypatch.setattr(RP, "DOC", doc)
    monkeypatch.setattr(RP, "outputs", lambda *a, **k: {"A.md": "текст\n"})
    RP.main(["--check", "dev"])
    assert stamp(doc / "A.md") == snap[str(doc / "A.md")], "файл переписан в режиме проверки"


def test_m16b_report_check_same_content_file_untouched(tmp_path, monkeypatch):
    _same_content_property(tmp_path, monkeypatch)


def test_m16b_mutant_sync_rewrites_same_content_in_check_is_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(RP.R9, "sync", mutant(RP.R9.sync, "if old is None and not check:", "if old is None or old == s:"))   # запись тем же содержимым и в режиме проверки
    with pytest.raises(AssertionError, match="переписан в режиме проверки"):
        _same_content_property(tmp_path, monkeypatch)


@pytest.fixture
def done(tmp_path):
    path, out = tmp_path / "REESTR.csv", tmp_path / "out"
    out.mkdir()
    for h in LD.HS:
        for i in LD.registered(h):
            reestr.register(i, "T4", "C12", "dev", *SHA, "тест", path, h=h)
    RUN.run_h(5, path, out, fr=frame5(), sha=SHA, pin=False, log=QUIET)
    return path, out


def _run_check_property(done):
    path, out = done
    files = [path, *sorted(out.iterdir())]
    snap = age(files)
    assert RUN.check((5,), path, out, QUIET) == 0
    assert {str(f): stamp(f) for f in files} == snap, "файл переписан бегуном в режиме --check"      # ни один файл не переписан, даже тем же содержимым
    assert sorted(out.iterdir()) == files[1:]                                                          # и новых нет


def test_m16b_run_check_does_not_touch_files(done):
    _run_check_property(done)


def test_m16b_mutant_run_check_rewrites_same_content_is_caught(done, monkeypatch):
    path, out = done
    mut = mutant(RUN.check, "bad = IO.check_file(h, out, path)", "bad = IO.check_file(h, out, path); IO.unit_path(h, out).write_bytes(IO.unit_path(h, out).read_bytes())")
    monkeypatch.setattr(RUN, "check", mut)
    with pytest.raises(AssertionError, match="переписан бегуном"):
        _run_check_property(done)
