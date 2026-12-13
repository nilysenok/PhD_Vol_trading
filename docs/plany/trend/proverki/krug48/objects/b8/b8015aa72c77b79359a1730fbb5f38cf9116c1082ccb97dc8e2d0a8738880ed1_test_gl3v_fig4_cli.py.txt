"""Р4-FIG: CLI — неизвестный флаг, два флага, запуск без флага: rc 2, ничего не записано; `--check` не пишет и зелёный."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs/otchety/gl3v/FIG"


def run(*args):
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.gl3v.fig4.build", *args], cwd=ROOT, capture_output=True,
                          text=True, timeout=300)


def snap():
    return {p.name: p.stat().st_mtime_ns for p in FIG.iterdir()}


@pytest.mark.parametrize("args", [(), ("--help",), ("--chek",), ("--write", "--check"), ("write",)])
def test_bad_args_refuse_and_write_nothing(args):
    before = snap()
    r = run(*args)
    assert r.returncode == 2 and "использование" in r.stderr
    assert snap() == before


def test_check_is_green_and_writes_nothing():
    before = snap()
    r = run("--check")
    assert r.returncode == 0 and r.stdout.startswith("ОК"), r.stdout + r.stderr
    assert snap() == before
