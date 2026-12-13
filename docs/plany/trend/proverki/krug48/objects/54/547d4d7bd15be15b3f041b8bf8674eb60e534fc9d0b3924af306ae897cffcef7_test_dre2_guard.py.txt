"""E5T: изоляция (№ 43/52, № 204 г) и стиль тестов: сторож-фикстура ловит утечку `r_loss.W5G` и запись в боевые каталоги; в тестах нет запрещённых конструкций; тест не пишет в `data/dre_fwd`."""
import subprocess
import sys
import textwrap
from pathlib import Path

from dre2_helpers import ROOT, guard  # noqa: F401

TESTS = Path(__file__).parent


def _run_inner(tmp_path, body):
    f = tmp_path / "test_inner_guard.py"
    f.write_text("import sys\nsys.path.insert(0, %r)\nfrom dre2_helpers import guard  # noqa\n%s\n" % (str(TESTS), textwrap.dedent(body)), encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "pytest", str(f), "-q", "-p", "no:cacheprovider", "-p", "no:warnings", "-x"], cwd=str(tmp_path), capture_output=True, text=True)
    return r.returncode, r.stdout


def test_guard_fails_a_test_that_leaks_w5g_substitution(tmp_path):
    rc, out = _run_inner(tmp_path, """
        def test_leak():
            from models_v2.s18 import r_loss as RL
            RL.W5G = "/nonexistent/leak.parquet"
    """)
    assert rc != 0 and "r_loss.W5G" in out, out[-600:]


def test_guard_passes_a_clean_test(tmp_path):
    rc, out = _run_inner(tmp_path, """
        def test_clean():
            assert True
    """)
    assert rc == 0, out[-400:]


def test_guard_fails_when_boundary_snapshot_changes_during_test(tmp_path):
    """Запись в боевой каталог имитируется подменой снимка внутри теста (боевые каталоги не создаются)."""
    rc, out = _run_inner(tmp_path, """
        def test_changes_boundary():
            import dre2_helpers as H
            H._snap_live = lambda: {"data/dre_fwd/x": "изменено"}
    """)
    assert rc != 0 and "data/dre_fwd" in out, out[-600:]


def test_no_forbidden_constructs_in_own_test_files():
    bad = ["python3 " + "-c", "/dev/" + "null", "2>" + "&1", "<<" + "EOF", "sed " + "-i", "os.system(", "shell=True", "urlopen(", "requests.", "socket."]
    mine = sorted(TESTS.glob("test_dre2_*.py")) + [TESTS / "dre2_helpers.py", TESTS / "dre2_fakes.py", TESTS / "dre2_mid_helpers.py", TESTS / "dre2_top_helpers.py"]
    hits = [(p.name, s) for p in mine for s in bad if s in p.read_text(encoding="utf-8") and p.name != "test_dre2_guard.py"]
    assert not hits, hits


def test_test_files_do_not_name_boundary_paths_for_writing():
    """Боевые пути data/dre_fwd, OPENED_DRE_r3.json, FREEZE_r3.json в тестах — только читаются в снимке или заменены на tmp; прямой записи (write_text/to_parquet/open('w')) в них нет."""
    import re
    for p in sorted(TESTS.glob("test_dre2_*.py")) + [TESTS / "dre2_fakes.py", TESTS / "dre2_helpers.py"]:
        txt = p.read_text(encoding="utf-8")
        assert not re.search(r"ROOT\s*/\s*[\"']data/dre_fwd[^\n]*(write|to_parquet|mkdir)", txt), p.name
