"""AM-FEAT: CLI-проверки `--check-nest`, `--check-window`, `--check-pit` (гейты F.G1–F.G3) завершаются кодом 0, печатают «ОК» и ТОЛЬКО ЧИТАЮТ:
sha256 всех выходов в каталогах `data/regen/harj_struct|harj_x1`, `docs/otchety/harj_struct|harj_x1` до и после равны (AM-M8, № 123).
Запись `--write` здесь не вызывается."""
import subprocess
import sys

import pytest

import s18_am_feat_helpers as H


def run(mode):
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.am_feat", mode], cwd=H.ROOT, capture_output=True, text=True, timeout=600)


@pytest.mark.parametrize("mode", ("--check-nest", "--check-window", "--check-pit"))
def test_cli_check_ok_and_reads_only_am_m8(mode):
    before = H.snapshot()
    r = run(mode)
    after = H.snapshot()
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-400:]
    assert r.stdout.strip().endswith("ОК"), r.stdout[-400:]
    assert before == after, sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    assert "ЛОВИТСЯ" in r.stdout and "НЕ ЛОВИТСЯ" not in r.stdout


def test_snapshot_detects_new_and_changed_file_positive_control(tmp_path):
    """Контроль самого снимка (на tmp_path, не в data/): новый и изменённый файл меняют снимок, иначе «только читает» слепа."""
    before = H.snapshot([tmp_path])
    (tmp_path / "f.txt").write_text("x")
    one = H.snapshot([tmp_path])
    assert one != before
    (tmp_path / "f.txt").write_text("y")
    assert H.snapshot([tmp_path]) != one
