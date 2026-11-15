"""RR-REG-T, мутации М7 (N в ключе: № 103, 178), М8 (реестр после прогона / запись до отказа: № 174), проверка по позиции (№ 164) и др.
на копиях `rr_reg.py` через `RR_MUT_DIR` (S_RR_SPEC разд. 8). Мутант = копия исходника с точечной заменой (число вхождений проверяется);
`tests/test_s18_rr_reg.py` запускается подпроцессом и обязан упасть именно на названных тестах; честная копия — контроль силы (rc 0, № 184).
Основное дерево не правится; копии — в scratchpad `rr_mut/reg_*` (или tmp_path)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "models_v2/s18/rr_reg.py"
TESTS = "tests/test_s18_rr_reg.py"
SCRATCH = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/rr_mut")

KNOWN = "test_register_known_answer_synthetic_checkpoint"
REAL = "test_register_real_copy_n_is_base_plus_four"
TAMP = "test_check_catches_tampering"
REFUSE = "test_refusals_before_any_write"
WRITE_FMT = 'raise SystemExit("CHECKPOINT.json: формат не совпадает с indent 1 / sorted keys")'
FMT_BLOCK = "    if _dump(cp) != raw:\n        " + WRITE_FMT + "\n"
DAYS_BLOCK = "    _need_days(days)\n    nb, wb = base_n(cp)"
MERGE = '    cp = json.loads(ckpt.read_text(encoding="utf-8"))     # слияние по свежему содержимому\n'
STATUS_LINE = "    if any(want.get(i) != s for i, s in zip(rows[\"id\"], rows[\"status\"])):"
TIMES = '    kt = R0._key_time(cp, "S.RR.eval")\n    return bad + ([] if kt is None or t < kt else ["registered_at не раньше времени ключа S.RR.eval"])'
N_LINE = '    ok = ok and k.get("n") == k["n_base"] + ADD and k.get("n_wide") == k["n_wide_base"] + ADD_WIDE\n'

MUTANTS = {
    # М7: N в ключе
    "M7a_n_equals_trials_rows": ([("n=nb + ADD, n_wide=wb + ADD_WIDE,", "n=len(_read(trials)) + ADD, n_wide=wb + ADD_WIDE,", 1)], [KNOWN]),
    "M7b_n_without_add": ([("n=nb + ADD,", "n=nb,", 1)], [KNOWN, REAL]),
    "M7c_n_wide_plus_4": ([("n_wide=wb + ADD_WIDE,", "n_wide=wb + ADD,", 1)], [KNOWN, REAL]),
    "M7d_base_is_min_over_keys": ([('return max(k["n"] for k in ks), max(k["n_wide"] for k in ks)', 'return min(k["n"] for k in ks), min(k["n_wide"] for k in ks)', 1)],
                                  ["test_base_n_known_answer_and_own_key_ignored", KNOWN]),
    "M7e_base_includes_own_key": ([(" and n != KEY", "", 1)], ["test_base_n_known_answer_and_own_key_ignored"]),
    "M7f_check_does_not_verify_n": ([(N_LINE, "    ok = ok\n", 1)], [TAMP + "[n-", TAMP + "[n_wide-"]),
    # М8: реестр после прогона, запись до отказа (№ 174)
    "M8a_days_checked_after_write": ([(DAYS_BLOCK, "    nb, wb = base_n(cp)", 1), (MERGE, "    _need_days(days)\n" + MERGE, 1)], [REFUSE + "[nodays-", REFUSE + "[version-"]),
    "M8b_outputs_not_refused": ([("    if _outs(rr_dir):\n", "    if False:\n", 1)], [REFUSE + "[outs-"]),
    "M8c_existing_id_not_refused": ([("    if have:\n", "    if False:\n", 1)], [REFUSE + "[id-", "test_repeat_registration_refused_and_nothing_changes"]),
    "M8d_existing_key_not_refused": ([("    if KEY in cp:\n", "    if False:\n", 1)], [REFUSE + "[key-"]),
    "M8e_format_not_refused": ([(FMT_BLOCK, "", 1)], [REFUSE + "[fmt-"]),
    "M8f_format_refused_after_write": ([(FMT_BLOCK, "", 1), (MERGE, FMT_BLOCK + MERGE, 1)], [REFUSE + "[fmt-"]),
    "M8g_registry_overwritten_not_appended": ([('trials.open("a",', 'trials.open("w",', 1)], [KNOWN, REAL]),
    "M8h_other_checkpoint_keys_dropped": ([("tmp.write_text(_dump(cp),", "tmp.write_text(_dump({KEY: cp[KEY]}),", 1)], [KNOWN]),
    "M8i_prior_sha_of_other_bytes": ([("hashlib.sha256(prior).hexdigest()", 'hashlib.sha256(prior + b"x").hexdigest()', 1)], [KNOWN, REAL]),
    "M8j_check_registration_after_outputs_not_checked": ([("    if ps and not t <", "    if False and ps and not t <", 1)], ["test_check_time_order_outputs_days_eval"]),
    "M8k_check_days_time_not_checked": ([("    if days.exists() and t <", "    if False and days.exists() and t <", 1)], ["test_check_time_order_outputs_days_eval"]),
    "M8l_check_eval_key_time_not_checked": ([(TIMES, "    return bad", 1)], ["test_check_time_order_outputs_days_eval"]),
    # №164: проверка по id, не по позиции
    "P1_rows_by_tail_position": ([('rows = cur[cur["id"].isin(IDS)]', "rows = cur.tail(len(IDS))", 1)], ["test_check_is_by_id_not_by_position_extra_row_after"]),
    "P2_status_by_position": ([(STATUS_LINE, '    if any(r[4] != s for r, s in zip(ROWS, rows["status"])):', 1)], ["test_check_is_by_id_not_by_position_reordered"]),
    "P3_status_not_checked": ([(STATUS_LINE, "    if False:", 1)], [TAMP + "[status-"]),
    # подмена прежних строк / ключа
    "T1_prior_part_not_checked": ([('if "prior_bytes" in k and', 'if False and "prior_bytes" in k and', 1)], [TAMP + "[prior-"]),
    "T2_registered_at_not_single": ([("    if len(reg) != 1:", "    if False:", 1)], [TAMP + "[stamps-"]),
    "T3_spec_sha_not_checked": ([('(("spec_sha256", spec), ("audit_sha256", audit)', '(("audit_sha256", audit)', 1)], [TAMP + "[spec-"]),
    "T4_archive_sha_not_checked": ([('k.get("archive_sha256") == archive_sha()', "True", 1)], [TAMP + "[archive-"]),
    "T5_row_count_not_checked": ([('    if len(rows) != len(IDS) or set(rows["id"]) != set(IDS) or rows["id"].duplicated().any():', "    if False:", 1)], [TAMP + "[missing-", TAMP + "[dup-"]),
    "T6_check_writes": ([('    cur = _read(trials)\n    rows = cur[', '    trials.write_bytes(trials.read_bytes() + b"\\n")\n    cur = _read(trials)\n    rows = cur[', 1)], ["test_check_is_read_only"]),
    "T7_require_inverted": ([('    if cfg not in set(_read(trials)["id"]):', '    if cfg in set(_read(trials)["id"]):', 1)], ["test_require"]),
}


def _plant(name: str, edits, tmp_path: Path) -> Path:
    base = SCRATCH if SCRATCH.parent.exists() else tmp_path
    d = base / ("reg_" + name)
    d.mkdir(parents=True, exist_ok=True)
    src = SRC.read_text(encoding="utf-8")
    for old, new, cnt in edits:
        assert src.count(old) == cnt, "мутант %s: %r найдено %d раз, ожидалось %d" % (name, old, src.count(old), cnt)
        src = src.replace(old, new)
    (d / "rr_reg.py").write_text(src, encoding="utf-8")
    return d


def _run(d: Path):
    env = {**os.environ, "RR_MUT_DIR": str(d)}
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rf", TESTS], cwd=ROOT, env=env, capture_output=True, text=True)


@pytest.mark.skipif(bool(os.environ.get("RR_MUT_DIR")), reason="в режиме RR_MUT_DIR работает сам набор tests/test_s18_rr_reg.py")
class TestMutants:
    def test_honest_copy_passes_control(self, tmp_path):
        r = _run(_plant("honest", [], tmp_path))
        assert r.returncode == 0, r.stdout[-1500:]

    @pytest.mark.parametrize("name", sorted(MUTANTS))
    def test_mutant_is_caught_by_named_tests(self, name, tmp_path):
        edits, expected = MUTANTS[name]
        r = _run(_plant(name, edits, tmp_path))
        assert r.returncode == 1, "мутант %s не пойман:\n%s" % (name, r.stdout[-1500:])
        failed = [ln for ln in r.stdout.splitlines() if ln.startswith("FAILED ")]
        for t in expected:
            assert any(("::" + t) in ln for ln in failed), "мутант %s: тест %s не упал; упали: %s" % (name, t, failed)
