"""Рисунки главы 3 (Р2-FIG): CLI — неизвестный флаг и запуск без флага отказывают без записи; `--check` ничего не пишет."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import gl3v_fig_helpers as H
from models_v2.gl3v.fig import build

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "docs/otchety/gl3v/FIG"


def run(*args):
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.gl3v.fig.build", *args], cwd=ROOT,
                          capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("args", [(), ("--help",), ("--chek",), ("--write", "--check"), ("write",)])
def test_unknown_or_missing_flag_refuses_and_writes_nothing(args):
    before = H.snapshot(REAL)
    r = run(*args)
    assert r.returncode == 2 and "использование" in r.stderr
    assert H.snapshot(REAL) == before


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fig")
    m, t = H.make(tmp)
    out = tmp / "FIG"
    assert build.write(out, m, t) == 0
    return out, m, t


def test_write_makes_nine_pngs_nine_csv_and_reestr(written):
    out, _, _ = written
    names = sorted(p.name for p in out.iterdir())
    assert sum(n.endswith(".png") for n in names) == 9 and sum(n.endswith(".csv") for n in names) == 9
    assert "FIG_REESTR.md" in names and not any(n.endswith(".tmp") for n in names)


def test_check_is_green_and_writes_nothing(written):
    out, m, t = written
    before = H.snapshot(out)
    assert build.check(out, m, t) == 0
    assert H.snapshot(out) == before


def test_check_on_missing_dir_is_red_and_does_not_create_it(tmp_path):
    m, t = H.make(tmp_path)
    out = tmp_path / "net"
    assert build.check(out, m, t) == 1
    assert not out.exists()
