"""Р4-PRES: CLI генератора — неизвестный флаг и вызов без флага отказывают без записи (rc 2)."""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from models_v2.gl3v.pres import build

ROOT = Path(__file__).resolve().parents[1]
PRES = ROOT / "docs/otchety/gl3v/PRES"


def _digest() -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(PRES.glob("*")) if p.is_file()}


def _run(*flags: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.gl3v.pres.build", *flags], cwd=ROOT, capture_output=True, text=True)


@pytest.mark.parametrize("flags", [("--chek",), ("--help",), (), ("--write", "--check"), ("--write", "--x")])
def test_unknown_or_missing_flag_refuses_without_write(flags):
    before = _digest()
    r = _run(*flags)
    assert r.returncode == 2
    assert _digest() == before


def test_main_returns_two_for_bad_args_in_process(tmp_path):
    assert build.main(["x", "--bogus"]) == 2
    assert build.main(["x"]) == 2


def test_module_has_main_guard():
    """Класс № 187: без `__main__` команда `-m` молча завершается rc 0 и ничего не проверяет."""
    r = _run("--chek")
    assert r.returncode != 0
    assert "usage" in r.stderr
