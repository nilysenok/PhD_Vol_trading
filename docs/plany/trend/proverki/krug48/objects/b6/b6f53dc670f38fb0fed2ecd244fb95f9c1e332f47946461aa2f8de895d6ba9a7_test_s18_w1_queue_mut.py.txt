"""W1-QUEUE-T, мутации на копиях `w1_queue.py` через `W1_MUT_DIR`: потоки не в окружении, k > 3 допущено, слот не эксклюзивен / отпущен раньше времени, пороги диска и памяти, rc не возвращается, журнал не пишется.
`tests/test_s18_w1_queue.py` — подпроцессом; обязан упасть на названных тестах; честная копия — rc 0 (№ 184)."""
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "models_v2/s18/w1_queue.py"
TESTS = ["tests/test_s18_w1_queue.py"]
SCRATCH = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w1_mut")
TH, THR, DISK, FIRST = "test_threads_in_environment_and_slot_held_during_run", "test_refuses_threads_over_three_or_below_one_and_runs_nothing", "test_refusal_thresholds_disk_40_mem_3", "test_takes_the_only_free_slot"
LIM = "40 * 2**30, 3 * 2**30, 12, 4"

MUTANTS = {
    "HONEST": ([], []),
    "Q1_threads_bound_12": ([("not 1 <= threads <= CORES // n", "not 1 <= threads <= CORES", 1)], [THR + "[4-", THR + "[5-", THR + "[12-", "test_threads_bound_follows_slot_count"]),
    "Q2_threads_lower_bound_zero": ([("not 1 <= threads <=", "not 0 <= threads <=", 1)], [THR + "[0-"]),
    "Q3_torch_threads_missing": ([(', "TORCH_NUM_THREADS")', ")", 1)], [TH]),
    "Q4_omp_threads_missing": ([('("OMP_NUM_THREADS", ', "(", 1)], [TH]),
    "Q5_threads_value_always_one": ([("{v: str(threads) for v in THREAD_VARS}", '{v: "1" for v in THREAD_VARS}', 1)], [TH, "test_threads_up_to_three_allowed"]),
    "Q6_env_not_passed": ([("env={**os.environ, **{v: str(threads) for v in THREAD_VARS}}", "env=None", 1)], [TH]),
    "Q7_disk_limit_30": ([(LIM, "30 * 2**30, 3 * 2**30, 12, 4", 1)], [DISK + "[39.9-"]),
    "Q8_mem_limit_2": ([(LIM, "40 * 2**30, 2 * 2**30, 12, 4", 1)], [DISK + "[100-2.9-"]),
    "Q9_disk_strict_boundary": ([("if d < MIN_DISK", "if d <= MIN_DISK", 1)], [DISK + "[40-"]),
    "Q10_mem_strict_boundary": ([("if m < MIN_MEM", "if m <= MIN_MEM", 1)], [DISK + "[100-3-"]),
    "Q11_refusal_ignored": ([("    if why:\n", "    if False:\n", 1)], [DISK + "[39.9-", "test_refusal_goes_to_log_with_reason"]),
    "Q12_rc_not_returned": ([("    f.close()\n    return rc", "    f.close()\n    return 0", 1)], ["test_exit_code_of_command_is_returned"]),
    "Q13_slot_not_exclusive": ([("                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)\n                return i, f", "                return i, f", 1)], [FIRST, "test_all_slots_busy_wait_exhausted_rc4_and_nothing_runs"]),
    "Q14_wait_exhausted_returns_zero": ([('log(team, "ожидание исчерпано", "-", 4, cmd)\n        return 4', 'log(team, "ожидание исчерпано", "-", 4, cmd)\n        return 0', 1)], ["test_all_slots_busy_wait_exhausted_rc4_and_nothing_runs"]),
    "Q15_slot_count_ignored": ([("    while True:\n        for i in range(n):", "    while True:\n        for i in range(N_SLOTS):", 1)], ["test_slot_count_limits_parallelism"]),
    "Q16_log_overwritten": ([("LOG.open(\"a\",", "LOG.open(\"w\",", 1)], ["test_log_records_start_end_rc_and_appends"]),
    "Q17_end_not_logged": ([('    log(team, "конец", i, rc, cmd)\n', "", 1)], ["test_log_records_start_end_rc_and_appends"]),
    "Q18_log_rc_missing": ([('    log(team, "конец", i, rc, cmd)\n', '    log(team, "конец", i, "-", cmd)\n', 1)], ["test_log_records_start_end_rc_and_appends"]),
    "Q19_slot_released_during_run": ([('    f.flush()\n    log(team, "старт"', '    f.flush()\n    fcntl.flock(f, fcntl.LOCK_UN)\n    log(team, "старт"', 1)], [TH]),
    "Q20_status_never_busy": ([("            except OSError:\n                f.seek(0)\n", '            except OSError:\n                rows.append("слот %d: свободен" % i)\n                continue\n                f.seek(0)\n', 1)], ["test_status_free_and_busy_lines", "test_all_slots_busy_wait_exhausted_rc4_and_nothing_runs"]),
    "Q21_team_not_validated": ([("team not in tuple(\"ABCDEF\") or ", "", 1)], ["test_refuses_bad_team_or_empty_command"]),
    "Q22_empty_command_ok": ([("or not cmd or ", "or ", 1)], ["test_refuses_bad_team_or_empty_command"]),
}


def _plant(name: str, edits, tmp_path: Path) -> Path:
    d = (SCRATCH if SCRATCH.parent.exists() else tmp_path) / ("queue_" + name)
    d.mkdir(parents=True, exist_ok=True)
    src = SRC.read_text(encoding="utf-8")
    for old, new, cnt in edits:
        assert src.count(old) == cnt, "мутант %s: %r найдено %d раз, ожидалось %d" % (name, old[:60], src.count(old), cnt)
        src = src.replace(old, new)
    (d / "w1_queue.py").write_text(src, encoding="utf-8")
    return d


_FUT = {}


def _run(name, tmp_path):
    d = _plant(name, MUTANTS[name][0], tmp_path)
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rf", *TESTS], cwd=ROOT, env={**os.environ, "W1_MUT_DIR": str(d)}, capture_output=True, text=True)


def _result(name, tmp_path):
    """Все мутанты запускаются параллельно (6 потоков) при первом обращении — набор укладывается в лимит хука; у каждого свой каталог и процесс."""
    if not _FUT:
        pool = ThreadPoolExecutor(6)
        for n in MUTANTS:
            _FUT[n] = pool.submit(_run, n, tmp_path)
    return _FUT[name].result()


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutant_is_caught(name, tmp_path):
    edits, must = MUTANTS[name]
    r = _result(name, tmp_path)
    if name == "HONEST":
        assert r.returncode == 0, r.stdout[-1500:]
        return
    assert r.returncode != 0, "мутант %s не пойман" % name
    for t in must:
        pats = (t, t[:-1] + "]") if t.endswith("-") else (t,)       # "[имя-" = префикс id "[имя-…]" или "[имя]"
        assert any(l.startswith("FAILED") and any(p in l for p in pats) for l in r.stdout.splitlines()), "мутант %s: тест %s не упал\n%s" % (name, t, r.stdout[-1500:])
