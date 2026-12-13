"""E3T: медленная проверка (`DRE2_SLOW=1`): реальный `python3 -m models_v2.s19.dre2_nodes --check-arx` подпроцессом (rc 0, «ok», нет «FAIL»)."""
import subprocess
import sys

from dre2_helpers import ROOT, SLOW, guard  # noqa: F401

pytestmark = SLOW


def test_cli_check_arx_real_run_rc0_ok_and_snapshot_equal():
    for i in range(2):     # снимок data/fwd2 может измениться от параллельной загрузки E1 — один повтор
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s19.dre2_nodes", "--check-arx"], cwd=str(ROOT), capture_output=True, text=True)
        if r.returncode == 0 or "снимок" not in r.stdout:
            break
    assert r.returncode == 0 and r.stdout.strip().endswith("ok") and "FAIL" not in r.stdout, (r.stdout[-500:], r.stderr[-300:])
    assert "секунды nodes_at(2026-11-10)" in r.stdout


def test_cli_without_flag_prints_usage_rc2():
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s19.dre2_nodes"], cwd=str(ROOT), capture_output=True, text=True)
    assert r.returncode == 2 and "usage" in r.stdout
