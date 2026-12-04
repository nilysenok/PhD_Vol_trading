"""K2: вынесенный код V4.1 (`v41_c22a/`, нужен для C у S1, S2) равен git-объекту коммита c22a4b367."""
import hashlib
import subprocess
from pathlib import Path

KOREN = Path(__file__).resolve().parents[1]
KOD = KOREN / "moex_volatility" / "kontr" / "v41_c22a"
IMYA = "strategies_walkforward_v4_1.py"


def iz_git():
    return subprocess.run(["git", "-C", str(KOREN), "show", f"c22a4b367:moex_volatility/scripts/{IMYA}"],
                          capture_output=True, check=True).stdout


def test_fajl_ravno_git_obektu_pobajtno():
    assert iz_git() == (KOD / IMYA).read_bytes()


def test_sha256sums_sovpadaet():
    stroki = [s for s in (KOD / "SHA256SUMS.txt").read_text().splitlines() if s and not s.startswith("#")]
    assert len(stroki) == 1
    h, name = stroki[0].split()
    assert name == IMYA and hashlib.sha256((KOD / IMYA).read_bytes()).hexdigest() == h


def test_mutaciya_pravka_fajla_lovitsya():
    assert iz_git() + b"\n# edit\n" != iz_git()
    assert hashlib.sha256(iz_git() + b"\n# edit\n").hexdigest() != hashlib.sha256(iz_git()).hexdigest()
