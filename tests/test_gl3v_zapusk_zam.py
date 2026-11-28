"""Р4-COV п. 4: журнал запусков — версия кода «коммит + sha замыкания»; совместимость со старыми строками; мутант «sha без файла замыкания»."""
from __future__ import annotations

import re
import sys
from argparse import Namespace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.common import zapusk, zapusk_zam as zam  # noqa: E402

OLD_HEADER = ["task_id", "pid", "started_at", "git_rev", "dirty", "model", "h", "resources", "status", "out_path", "rc", "ended_at", "cmd"]
CMD = ["python3", "-W", "ignore", "-m", "models_v2.pkg.a"]


def tree(tmp_path: Path) -> Path:
    """a (from . import b) -> b (import models_v2.pkg.c) -> c; d — не импортируется."""
    p = tmp_path / "models_v2" / "pkg"
    p.mkdir(parents=True)
    (tmp_path / "models_v2" / "__init__.py").write_text("", encoding="utf-8")
    (p / "__init__.py").write_text("", encoding="utf-8")
    (p / "a.py").write_text("from . import b\n", encoding="utf-8")
    (p / "b.py").write_text("import models_v2.pkg.c\nimport numpy\n", encoding="utf-8")
    (p / "c.py").write_text("X = 1\n", encoding="utf-8")
    (p / "d.py").write_text("Y = 1\n", encoding="utf-8")
    return tmp_path


def assert_tracks(root: Path) -> None:
    """Правка файла замыкания (c.py, два уровня импорта) меняет sha; правка постороннего d.py — нет."""
    before = zam.closure_sha(CMD, root)
    (root / "models_v2/pkg/d.py").write_text("Y = 2\n", encoding="utf-8")
    assert zam.closure_sha(CMD, root) == before
    (root / "models_v2/pkg/c.py").write_text("X = 2\n", encoding="utf-8")
    assert zam.closure_sha(CMD, root) != before


def test_closure_has_transitive_files_and_packages(tmp_path):
    root = tree(tmp_path)
    names = [f.relative_to(root).as_posix() for f in zam.closure_files(CMD, root)]
    assert names == ["models_v2/__init__.py", "models_v2/pkg/__init__.py", "models_v2/pkg/a.py", "models_v2/pkg/b.py", "models_v2/pkg/c.py"]


def test_sha_tracks_closure_file(tmp_path):
    assert_tracks(tree(tmp_path))


def test_mutant_sha_without_closure_file_is_caught(tmp_path, monkeypatch):
    """Мутант: sha только от файла команды — правка c.py его не меняет; тест обязан упасть."""
    monkeypatch.setattr(zam, "closure_files", lambda cmd, root=zam.ROOT: [zam.entry(cmd, root)])
    with pytest.raises(AssertionError):
        assert_tracks(tree(tmp_path))


def test_mutant_name_not_in_hash_is_caught(tmp_path):
    """Файлы с одинаковым содержимым в разных местах — разный sha (имя входит в хэш)."""
    a, b = tree(tmp_path / "a"), tree(tmp_path / "b")
    (b / "models_v2/pkg/c2.py").write_text("X = 1\n", encoding="utf-8")
    (b / "models_v2/pkg/b.py").write_text("import models_v2.pkg.c2\n", encoding="utf-8")
    (a / "models_v2/pkg/b.py").write_text("import models_v2.pkg.c\n", encoding="utf-8")
    assert zam.closure_sha(CMD, a) != zam.closure_sha(CMD, b)


def test_command_without_code_file_has_no_closure(tmp_path):
    root = tree(tmp_path)
    assert zam.closure_sha(["sleep", "1"], root) == zam.NONE
    assert zam.closure_sha([], root) == zam.NONE


def test_real_module_closure_includes_imports_of_the_real_command():
    fs = {f.relative_to(ROOT).as_posix() for f in zam.closure_files(["python3", "-m", "models_v2.gl3v.cov.build"])}
    assert {"models_v2/gl3v/cov/build.py", "models_v2/gl3v/cov/cells.py", "models_v2/gl3v/cov/src.py", "models_v2/gl3v/cov/fin.py", "models_v2/gl3v/cov/status.py"} <= fs  # Р4-COV2: cov больше не читает svod/hyb.py (гибрид — из T4/C4)


def test_header_unchanged_and_old_rows_still_valid(tmp_path):
    assert zapusk.HEADER == OLD_HEADER
    log = tmp_path / "Z.csv"
    old = dict.fromkeys(OLD_HEADER, "")
    old.update(task_id="old", pid="1", started_at="2026-11-27T15:00:00+03:00", git_rev="a" * 40, dirty="нет", model="m", h="1", status="ok", rc="0",
               ended_at="2026-11-27T15:01:00+03:00", cmd="c")
    zapusk.append(old, log)
    assert zapusk.check(log) == []
    assert zapusk.read(log)[0]["git_rev"] == "a" * 40


def test_run_wrapped_writes_commit_plus_closure_sha(tmp_path):
    log = tmp_path / "Z.csv"
    a = Namespace(task="t1", model="m", h=1, threads=1, out=str(tmp_path / "out"))
    rc = zapusk.run_wrapped(a, [sys.executable, "-W", "ignore", "-m", "models_v2.gl3v.cov.known"], log)
    rows = zapusk.read(log)
    assert rc == 0 and [r["status"] for r in rows] == ["running", "ok"]
    for r in rows:
        assert re.fullmatch(r"[0-9a-f]{40}\+[0-9a-f]{16}", r["git_rev"]), r["git_rev"]
    assert rows[0]["git_rev"] == rows[1]["git_rev"] and zapusk.check(log) == []
    assert rows[0]["git_rev"].split("+")[1] == zam.closure_sha(["x", "-m", "models_v2.gl3v.cov.known"])


def test_unknown_flag_still_refuses_without_write():
    with pytest.raises(SystemExit):
        zapusk.main(["--chek"])
