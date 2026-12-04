"""K1 / G1: вынесенный код v4_c22a равен git-объектам коммита c22a4b367 (и SHA256SUMS.txt)."""
import hashlib
import subprocess
from pathlib import Path

import pytest

KOREN = Path(__file__).resolve().parents[1]
KOD = KOREN / "moex_volatility" / "kontr" / "v4_c22a"
KOMMIT = "c22a4b367"
FAJLY = ["strategies_walkforward", "strategies_walkforward_v4", "s5_rerun", "s5s6_rerun"]


def git(*args):
    return subprocess.run(["git", "-C", str(KOREN), *args], capture_output=True, text=True, check=True).stdout.strip()


def ravno_git_obektu(path, obekt):
    return git("hash-object", str(path)) == obekt


@pytest.mark.parametrize("name", FAJLY)
def test_fajl_ravno_git_obektu(name):
    obekt = git("rev-parse", f"{KOMMIT}:moex_volatility/scripts/{name}.py")
    assert ravno_git_obektu(KOD / f"{name}.py", obekt)
    # побайтно: содержимое объекта в коммите = файл
    iz_git = subprocess.run(["git", "-C", str(KOREN), "show", f"{KOMMIT}:moex_volatility/scripts/{name}.py"],
                            capture_output=True, check=True).stdout
    assert iz_git == (KOD / f"{name}.py").read_bytes()


def test_sha256sums_sovpadayut():
    stroki = [s for s in (KOD / "SHA256SUMS.txt").read_text().splitlines() if s and not s.startswith("#")]
    assert sorted(s.split()[1] for s in stroki) == sorted(f"{n}.py" for n in FAJLY)
    for s in stroki:
        h, name = s.split()
        assert hashlib.sha256((KOD / name).read_bytes()).hexdigest() == h


def test_mutaciya_pravka_fajla_lovitsya(tmp_path):
    name = FAJLY[0]
    obekt = git("rev-parse", f"{KOMMIT}:moex_volatility/scripts/{name}.py")
    kopiya = tmp_path / f"{name}.py"
    kopiya.write_bytes((KOD / f"{name}.py").read_bytes() + b"\n# edit\n")
    assert not ravno_git_obektu(kopiya, obekt)
