"""IV-SYN, тестировщик: CLI-проверки автора (`iv_syn_chk`) — боевой путь и «только читает» (IV-M9, № 123, Y.G1–Y.G4). Каждая тяжёлая проверка — один прогон на файл.
Ничего не пишут в data/, docs/, реестр, CHECKPOINT (№ 145): мутант записи — во временный файл, подменяющий S.CSV."""
import hashlib
import subprocess
import sys

import pytest

import torch  # noqa: F401  (первым, класс № 152)
from models_v2.s18 import iv_syn as SY
from models_v2.s18 import iv_syn_chk as CK

ROOT = SY.ROOT
CKPT = ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def writer(f, text):
    def fn():
        f.write_text(text, encoding="utf-8")
        return []
    return fn


def test_run_wrapper_reports_change_of_hashed_file_and_honest_fn_is_zero(tmp_path, monkeypatch):
    """IV-M9: проверка, записавшая файл из набора хэшей, обязана дать код 1; честная — 0."""
    f = tmp_path / "S_IV_SYN.csv"
    f.write_text("key,value,status\n", encoding="utf-8")
    monkeypatch.setattr(SY, "CSV", f)
    assert CK.run(lambda: [], "--check") == 0
    assert CK.run(writer(f, "key,value,status\nx,1,y\n"), "--check") == 1


def test_run_wrapper_catches_creation_of_the_csv_by_a_check(tmp_path, monkeypatch, capsys):
    f = tmp_path / "S_IV_SYN.csv"
    monkeypatch.setattr(SY, "CSV", f)                      # файла нет: создание файла проверкой — тоже изменение набора
    assert CK.run(writer(f, "a"), "--check") == 1 and "изменились" in capsys.readouterr().out


def test_cli_check_only_reads_and_creates_nothing():
    iv_out = lambda: sorted(str(p) for p in (ROOT / "data/regen/harj_struct").glob("IV/*"))      # noqa: E731
    before = (sha(SY.CSV), sha(CKPT), SY.CSV.exists(), iv_out())
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.iv_syn", "--check"], cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert (sha(SY.CSV), sha(CKPT), SY.CSV.exists(), iv_out()) == before
    if before[2]:
        assert r.returncode == 0 and "--check: ok" in r.stdout
    else:
        assert r.returncode == 1 and "сначала --write" in r.stdout


@pytest.mark.parametrize("flag", ["--check", "--check-pit", "--check-ctl"])
def test_cli_walk_checks_exit_zero_and_read_only(flag):
    before = (sha(SY.CSV), sha(CKPT))
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.iv_walk", flag], cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert (sha(SY.CSV), sha(CKPT)) == before
    assert r.returncode == 0 and ("%s: ok" % flag) in r.stdout, r.stdout[-600:]
