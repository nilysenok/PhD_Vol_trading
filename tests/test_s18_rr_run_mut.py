"""RR-RUN-T, UT.G1: мутации `rr_run.py` (М2 на уровне выхода, М8 — № 174, М9 — № 123, sha замыкания) на копиях через `RR_MUT_DIR`.
Мутант = копия исходника с точечной заменой (число вхождений проверяется), лежит в scratchpad/rr_mut/ (или tmp_path). Наборы `test_s18_rr_run.py` и
`test_s18_rr_run_chk.py` запускаются подпроцессом и обязаны упасть именно на названных тестах; честная копия — контроль силы (rc 0, № 184). Основное дерево не правится."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "models_v2/s18/rr_run.py"
SUITE = ["tests/test_s18_rr_run.py", "tests/test_s18_rr_run_chk.py"]
SCRATCH = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/rr_mut")
REG, NOREG, CHKREG = "test_refused_without_registration_of_any_id", "test_refused_when_registry_check_fails", "test_check_includes_registry_problems"
SER, FOUR, WRITE_OUT = "test_series_must_equal_rck_bitwise_by_column", "test_all_four_computed_before_first_write", "test_check_writes_into_out_is_detected"
MON = "test_check_catches_changed_C_and_theta_in_every_checked_month"
EXIST = "test_existing_different_output_refused_nothing_else_written"
SAVE = "    h0, bad = _hashes(out), RG.check()\n"
LOOP = "    for k in kinds:\n        dfs[k] = build(k, out)\n    if modules_sha() != m0:"
HASH = '    fs = [RG.TRIALS, RG.CKPT, *sorted(out.glob("*.parquet"))]'
STORE_IF = "    if p.exists() and not W._same(pd.read_parquet(p), df):"
PRE_IF = "        if p.exists() and not W._same(pd.read_parquet(p), dfs[k]):"

MUTANTS = {
    "A1_require_dropped": ([("        RG.require(ID[k])\n", "        pass\n", 1)], [REG]),
    "A2_registry_check_ignored": ([("    bad = RG.check()\n    if bad:", "    bad = RG.check()\n    if False:", 1)], [NOREG]),
    "A3_require_only_first_kind": ([("    for k in kinds:\n        RG.require(ID[k])", "    for k in kinds[:1]:\n        RG.require(ID[k])", 1)], [REG + "[S-RRKl", REG + "[S-RRD"]),
    "M2a_rck_check_removed_in_build": ([("    bad = same_as_rck(df)\n    if bad:", "    bad = []\n    if bad:", 1)], [SER, FOUR]),
    "M2b_rv_not_compared": ([('_TRUE = ("d", "t_plus", "rv")', '_TRUE = ("d", "t_plus")', 1)], [SER + "[rv-", FOUR]),
    "M2c_rv_by_tolerance_not_bitwise": ([("np.array_equal(df[c].to_numpy(), rck[c].to_numpy())", "np.allclose(df[c].to_numpy().astype('float64'), rck[c].to_numpy().astype('float64'), rtol=1e-6)", 1)],
                                        [SER + "[rv-"]),
    "T1_time_limit_ignored": ([("    if el > LIMIT[kind]:", "    if False:", 1)], ["test_time_limit_refused_before_write"]),
    "S1_sha_check_removed": ([("    if modules_sha() != m0:", "    if False:", 1)], ["test_modules_sha_changed_during_run"]),
    "S2_sha_taken_after_build": ([(LOOP, "    for k in kinds:\n        dfs[k] = build(k, out)\n    m0 = modules_sha()\n    if modules_sha() != m0:", 1)], ["test_modules_sha_changed_during_run"]),
    "S3_sha_without_closure_prefixes": ([('("r_*.py", "cm_*.py", "rd_*.py", "rr_*.py")', '("r_*.py", "rr_*.py")', 1)], ["test_modules_sha_covers_closure_files"]),
    "W1_existing_not_refused_before_writes": ([(PRE_IF, "        if False:", 1)], [EXIST + "[rrkl", EXIST + "[rrkp", EXIST + "[rrd"]),
    "W2_store_overwrites": ([(STORE_IF, "    if False:", 1)], ["test_store_itself_refuses_overwrite"]),
    "W3_identical_rerun_refused": ([(STORE_IF, "    if p.exists():", 1)], ["test_rerun_with_identical_content_is_allowed"]),
    "W4_write_false_writes": ([("    for k in kinds if write else ():\n        store(k, dfs[k], out)", "    for k in kinds:\n        store(k, dfs[k], out)", 1)], ["test_write_false_writes_nothing"]),
    "W5_tmp_left_not_replaced": ([("    tmp.replace(p)", "    df.to_parquet(p, index=False)", 1)], ["test_happy_path_writes_four"]),
    "H1_check_does_not_compare_hashes": ([('    return bad + ["--check изменил файлы"] * (_hashes(out) != h0)', "    return bad", 1)], [WRITE_OUT, "test_check_modifying_registry", "test_check_changed_module_sha"]),
    "H2_hashes_without_checkpoint": ([(HASH, '    fs = [RG.TRIALS, *sorted(out.glob("*.parquet"))]', 1)], ["test_check_modifying_registry"]),
    "H3_hashes_without_registry": ([(HASH, '    fs = [RG.CKPT, *sorted(out.glob("*.parquet"))]', 1)], ["test_check_modifying_registry"]),
    "H4_hashes_without_outputs": ([(HASH, "    fs = [RG.TRIALS, RG.CKPT]", 1)], [WRITE_OUT]),
    "H5_hashes_without_modules": ([("| modules_sha()\n", "\n", 1)], ["test_check_changed_module_sha"]),
    "C1_check_ignores_registry": ([(SAVE, "    h0, bad = _hashes(out), []\n", 1)], [CHKREG]),
    "C2_check_skips_rck": ([('        bad += ["%s: %s ≠ rck.parquet" % (k, c) for c in same_as_rck(df)]\n', "", 1)], ["test_check_catches_changed_rck_columns_in_file"]),
    "C3_check_skips_C": ([('np.array_equal(res["C"], df["C"].to_numpy()[a:b]) and ', "", 1)], [MON + "[C-"]),
    "C4_check_skips_theta": ([("all(np.array_equal(th[i], res[\"theta\"]) for i in range(b - a))", "True", 1)], [MON + "[theta-"]),
    "C5_check_skips_lam_c_m": ([('all(np.array_equal(np.asarray(res[q]), df[q].to_numpy()[a], equal_nan=True) for q in ("lam", "c", "m"))', "True", 1)],
                               ["test_check_catches_changed_lam_c_m_at_month_start"]),
    "C6_only_first_month": ([("if xd[a] >= pd.Timestamp(\"2020-08-03\")][:3]", "if xd[a] >= pd.Timestamp(\"2020-08-03\")][:1]", 1)], [MON + "[C-rrk-2]", MON + "[C-rrk-4]", "month_start[2-lam]", "month_start[4-lam]"]),
    "C7_missing_file_not_reported": ([('        bad.append("нет %s" % p.name)\n', "        pass\n", 1)], ["test_check_reports_missing_file"]),
    "C8_month_mismatch_not_reported": ([('        bad += ["%s: пересчёт месяцев ≠ parquet" % k] * (not ok)', "        pass", 1)], [MON, "month_start"]),
    "G1_main_check_rc_always_0": ([("            return 1 if bad else 0", "            return 0", 1)], ["test_main_check_return_codes", "test_main_run_dispatch"]),
    "G2_main_run_ignores_kind": ([('KINDS if sel == "all" else (sel,)', "KINDS", 1)], ["test_main_run_dispatch"]),
    "G3_check_archive_empty": ([("    return RG.check()\n\n\ndef main", "    return []\n\n\ndef main", 1)], ["test_main_run_dispatch"]),
}


def _plant(name, edits, tmp_path):
    d = (SCRATCH if SCRATCH.parent.exists() else tmp_path) / ("run_" + name)
    d.mkdir(parents=True, exist_ok=True)
    src = SRC.read_text(encoding="utf-8")
    for old, new, cnt in edits:
        assert src.count(old) == cnt, "мутант %s: %r найдено %d раз, ожидалось %d" % (name, old, src.count(old), cnt)
        src = src.replace(old, new)
    (d / "rr_run.py").write_text(src, encoding="utf-8")
    return d


def _run(d):
    env = {**os.environ, "RR_MUT_DIR": str(d), "NUMBA_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rf", *SUITE], cwd=ROOT, env=env, capture_output=True, text=True)


@pytest.mark.skipif(bool(os.environ.get("RR_MUT_DIR")), reason="в режиме RR_MUT_DIR работают сами наборы")
class TestMutants:
    def test_honest_copy_passes_control(self, tmp_path):
        r = _run(_plant("honest", [], tmp_path))
        assert r.returncode == 0, r.stdout[-1500:]

    @pytest.mark.parametrize("name", sorted(MUTANTS))
    def test_mutant_is_caught_by_named_tests(self, name, tmp_path):
        edits, expected = MUTANTS[name]
        r = _run(_plant(name, edits, tmp_path))
        failed = [ln for ln in r.stdout.splitlines() if ln.startswith("FAILED")]
        assert r.returncode == 1, "мутант %s не пойман:\n%s" % (name, r.stdout[-1500:])
        for e in expected:
            assert any(e in ln for ln in failed), "мутант %s: не упал %s\n%s" % (name, e, "\n".join(failed)[-1500:])
