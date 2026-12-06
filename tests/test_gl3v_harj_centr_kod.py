"""HARJ-CENTR, T4: `code_sha` охватывает все счётные модули пакета и пять файлов движка (`pd_spec`, `pd_dvizhok`, `pd_metr`, `pd_vybor`, `k3_dvizhok`); каждый модуль пакета отнесён к счётным или нет (новый неотнесённый — отказ);
счётные модули импортируют только счётные; правка любого файла меняет sha; правка кода после регистрации останавливает счёт (`need_registered`, `--reg`, `--check`). Мутанты: счётный модуль выпал из списка; файл движка выпал; стоп по коду снят."""
from __future__ import annotations

import ast
import shutil

from models_v2.gl3v.harj_centr import ct_reg as R, ct_spec as S
from tests.test_gl3v_harj_centr_kit import killed_assert, load_mutant, make_circle, must_raise

SP, RG = "models_v2.gl3v.harj_centr.ct_spec", "models_v2.gl3v.harj_centr.ct_reg"
ENGINE = {"pd_spec.py", "pd_dvizhok.py", "pd_metr.py", "pd_vybor.py", "k3_dvizhok.py"}
NOT_COUNTING = {"ct_komanda", "ct_krug", "ct_period", "ct_setka", "ct_sosedi", "ct_sverka", "ct_vybor", "ct_vyhody"}  # выходы, команды, развёртка сетки, соседи, сверка: не меняют числа и ряды


def check_cover(Sm) -> None:
    names = {p.name for p in Sm.code_files()}
    assert {f"{m}.py" for m in Sm.COUNT_MODULES} <= names, "счётный модуль не входит в code_sha"
    assert ENGINE <= names, f"в code_sha нет файлов движка: {sorted(ENGINE - names)}"
    assert all(p.exists() for p in Sm.code_files())


def test_code_files_cover_counting_modules_and_five_engine_files():
    check_cover(S)
    assert len(S.code_files()) == len(S.COUNT_MODULES) + 5


def test_every_package_module_is_classified():
    check_classified(S)


def test_counting_modules_import_only_counting_modules():
    for m in S.COUNT_MODULES:
        tree = ast.parse((S.PKG / f"{m}.py").read_text(encoding="utf-8"))
        used = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                used |= {a.name for a in node.names} if node.module is None else {node.module}
        bad = {u for u in used if u.startswith("ct_") and u not in S.COUNT_MODULES}
        assert not bad, f"{m} импортирует несчётные модули {sorted(bad)} — их правка не попала бы в code_sha"


def test_code_sha_changes_on_edit_of_each_file(tmp_path, monkeypatch):
    copies = []
    for p in S.code_files():
        q = tmp_path / p.parent.name / p.name
        q.parent.mkdir(exist_ok=True)
        shutil.copy(p, q)
        copies.append(q)
    monkeypatch.setattr(S, "code_files", lambda: copies)
    base = S.code_sha()
    for q in copies:
        old = q.read_bytes()
        q.write_bytes(old + "\n# правка".encode("utf-8"))
        assert S.code_sha() != base, f"правка {q.name} не меняет code_sha"
        q.write_bytes(old)
    assert S.code_sha() == base


def test_edit_after_registration_stops_counting(tmp_path, monkeypatch):
    cells, _ = make_circle(monkeypatch, tmp_path)
    R.cmd_reg(12)
    R.need_registered(12, cells)
    assert R.check(12, cells) == []
    monkeypatch.setattr(S, "code_sha", lambda: "изменён")
    must_raise(SystemExit, R.need_registered, 12, cells)
    must_raise(SystemExit, R.cmd_reg, 12)  # код пакета изменён после записи code_sha
    assert any("sha кода" in b for b in R.check(12, cells))


def test_mutant_counting_module_dropped_from_code_sha():
    m = load_mutant(SP, 'COUNT_MODULES = ("ct_spec", "ct_dvizhok",', 'COUNT_MODULES = ("ct_spec",', "nodv")
    assert killed_assert(check_classified, m)


def test_mutant_engine_file_dropped_from_code_sha():
    m = load_mutant(SP, '+ [S3.PKG / "k3_dvizhok.py"]', "", "nok3")
    assert killed_assert(check_cover, m)


def test_mutant_stop_on_code_change_removed(tmp_path, monkeypatch):
    cells, _ = make_circle(monkeypatch, tmp_path)
    R.cmd_reg(12)
    m = load_mutant(RG, 'if any(r["code_sha"] != S.code_sha() for r in reg):', "if False:", "nocode")
    monkeypatch.setattr(S, "code_sha", lambda: "изменён")
    must_raise(SystemExit, R.need_registered, 12, cells)
    assert killed_assert(must_raise, SystemExit, m.need_registered, 12, cells)


def check_classified(Sm) -> None:
    """Каждый модуль пакета на диске отнесён к счётным (список `Sm.COUNT_MODULES`) или несчётным; неполный список счётных обнаруживается."""
    on_disk = {p.stem for p in S.PKG.glob("ct_*.py")}
    assert on_disk == set(Sm.COUNT_MODULES) | NOT_COUNTING, f"неотнесённые модули: {sorted(on_disk - set(Sm.COUNT_MODULES) - NOT_COUNTING)}"
