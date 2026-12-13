"""RR-EVAL-T, мутации М2 (оценка по RR* вместо RV), М7 (Холм N = числу строк / максимум по ключам; № 103, 178), М9 (`--check` пишет; № 123), порядок «ключ раньше таблиц» (№ 30), коды RR-DEC и правило 5.5
на копиях `rr_eval*.py` через `RR_MUT_DIR` (подпроцесс; `tests/s18_rr_eval_helpers.py` подставляет копии в пакет). Мутант = копия исходника с точечной заменой (число вхождений проверяется);
набор `tests/test_s18_rr_eval.py` обязан упасть именно на названных тестах; честная копия — контроль силы (rc 0, № 184). Основное дерево не правится; копии — в scratchpad `rr_mut/eval_*` (или tmp_path)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
S18 = ROOT / "models_v2/s18"
TESTS = "tests/test_s18_rr_eval.py"
SCRATCH = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/rr_mut")

QL = "test_qlike_and_deltas_are_by_rv_not_by_training_target"
CHG = "test_change_table_is_by_rv_known_numbers"
EMPTY = "test_check_is_empty_and_flags_tampered_table"
HOLM = "test_holm_n_is_registered_n_not_rows_not_max_over_keys"
REGN = "test_registered_n_from_own_key_known_answer"
FOREIGN = "test_check_catches_foreign_n_in_key_or_registration"
RO = "test_check_changes_no_file"
DETECT = "test_detector_catches_a_check_that_writes"
ORDER = "test_key_is_written_before_any_table_and_covers_their_sha"
TWICE = "test_second_write_and_write_over_tables_refused"
CODES = "test_rr_dec_seven_codes_on_substituted_tables"
PREC = "test_rr_dec_precedence_0_5_4_3_3z_2_1"
H4 = "test_h_rr4_is_separate_row_and_does_not_drive_code"
FORM = "test_formulate_table_of_known_answers"
THREE = "test_three_synthetic_pairs_exact_known_answers"

W_BLOCK = '    merge_checkpoint(ckpt, t, tx, inp, **paths)       # ключ S.RR.eval — до таблиц с p-значениями\n    for k, v in tx.items():\n        (Path(rep) / k).write_text(v, encoding="utf-8")\n'
W_SWAP = '    for k, v in tx.items():\n        (Path(rep) / k).write_text(v, encoding="utf-8")\n    merge_checkpoint(ckpt, t, tx, inp, **paths)\n'
CHECK_WRITE = '    t = compute(inp)\n    tx = texts(t, inp["tp"])\n    bad = [] if all('
CHECK_WRITE_NEW = '    t = compute(inp)\n    tx = texts(t, inp["tp"])\n    Path(ckpt).write_text(Path(ckpt).read_text(encoding="utf-8") + " ", encoding="utf-8")\n    bad = [] if all('
TREE = '    return {str(p): _sha(p) for p in ps if p.exists()}\n\n\ndef check('
TREE_NEW = '    return {}\n\n\ndef check('
N_CHK = '* (k.get("n_holm") != own.get("n") or k.get("n_holm_wide") != own.get("n_wide") or inp["N"] != own.get("n"))'
DEC5 = '    elif not p["H-RR1"]:\n        code = "5"\n    elif not p["H-RR2"]:\n        code = "4"\n'
DEC5_SWAP = '    elif not p["H-RR2"]:\n        code = "4"\n    elif not p["H-RR1"]:\n        code = "5"\n'

# имя -> ({файл: [(old, new, count)]}, [тесты, которые обязаны упасть])
MUTANTS = {
    # М2: оценка по RV, не по цели обучения RR*
    "M2a_whole_compute_by_rr": ({"rr_eval.py": [('rv, tp, F, fr = inp["rv"], inp["tp"], inp["F"], inp["frames"]', 'rv, tp, F, fr = inp["rr"], inp["tp"], inp["F"], inp["frames"]', 1)]}, [QL, CHG, EMPTY]),
    "M2b_losses_by_rr": ({"rr_eval.py": [("ls = T.losses(rv, F)", 'ls = T.losses(inp["rr"], F)', 1)]}, [QL, EMPTY]),
    "M2c_change_by_rr": ({"rr_eval.py": [('CH.change(rv, inp["d"], F, fr, act)', 'CH.change(inp["rr"], inp["d"], F, fr, act)', 1)]}, [CHG]),
    "M2d_qlike_check_removed": ({"rr_eval_chk.py": [("    bad += _qlike_by_rv(t, inp)\n", "", 1)], "rr_eval.py": [("ls = T.losses(rv, F)", 'ls = T.losses(inp["rr"], F)', 1)]}, [QL]),
    # М7: N Холма
    "M7a_holm_n_equals_rows": ({"rr_eval_tab.py": [("S.holm_n(p, N), S.holm_n(p, N_wide)", "S.holm_n(p, C.M_FAMILY), S.holm_n(p, N_wide)", 1)]}, [HOLM]),
    "M7b_registered_n_max_over_keys": ({"rr_eval_cfg.py": [("    own = _cp(ckpt).get(REG)\n", '    own = max((v for k, v in _cp(ckpt).items() if k.endswith(".registered") and isinstance(v, dict)), key=lambda v: v.get("n", 0), default=None)\n', 1)]}, [REGN]),
    "M7c_key_n_equals_rows": ({"rr_eval.py": [('n_holm=inp["N"],', 'n_holm=len(t["stats"][t["stats"]["kind"] == "main"]),', 1)]}, [HOLM]),
    "M7d_key_n_max_over_keys": ({"rr_eval.py": [('n_holm=inp["N"],', 'n_holm=max(v["n"] for k_, v in cp.items() if k_.endswith(".registered")),', 1)]}, [HOLM]),
    "M7e_check_does_not_verify_n": ({"rr_eval_chk.py": [(N_CHK, "* False", 1)]}, [FOREIGN]),
    # М9: --check только читает
    "M9a_check_writes_checkpoint": ({"rr_eval.py": [(CHECK_WRITE, CHECK_WRITE_NEW, 1)]}, [RO, EMPTY]),
    "M9b_tree_hash_blind": ({"rr_eval.py": [(TREE, TREE_NEW, 1)]}, [DETECT]),
    "M9c_check_writes_and_detector_blind": ({"rr_eval.py": [(CHECK_WRITE, CHECK_WRITE_NEW, 1), (TREE, TREE_NEW, 1)]}, [RO, DETECT]),
    # порядок записи и отказы (№ 30, 174)
    "O1_tables_before_key": ({"rr_eval.py": [(W_BLOCK, W_SWAP, 1)]}, [ORDER]),
    "O2_existing_key_not_refused": ({"rr_eval.py": [("    if KEY in cp:\n", "    if False:\n", 1)]}, [TWICE]),
    "O3_existing_tables_not_refused": ({"rr_eval.py": [("    if have:\n", "    if False:\n", 1)]}, [TWICE]),
    # RR-DEC
    "D1_order_5_and_4_swapped": ({"rr_eval_dec.py": [(DEC5, DEC5_SWAP, 1)]}, [CODES, PREC]),
    "D2_guard_ignored": ({"rr_eval_dec.py": [('    elif not guard_ok:\n        code = "3з"', '    elif False:\n        code = "3з"', 1)]}, [CODES, PREC]),
    "D3_h_rr4_drives_code": ({"rr_eval_dec.py": [('    elif not p["подтверждение H-RR1"]:', '    elif not (p["подтверждение H-RR1"] and p["H-RR4"]):', 1)]}, [H4]),
    "D4_hypothesis_not_strict": ({"rr_eval_dec.py": [("passed=bool(q[a] < q[b])", "passed=bool(q[a] <= q[b])", 1)]}, [CODES]),
    "D5_answer_yes_at_code_2": ({"rr_eval_dec.py": [('ANS = {"1": "да", "2": "численно да, не подтверждено"', 'ANS = {"1": "да", "2": "да"', 1)]}, [CODES]),
    "D6_confirmation_without_spa": ({"rr_eval_tab.py": [(' and r["p_spa_c"] < S.ALPHA)', ")", 1)]}, [CODES]),
    "D7_confirmation_without_delta_sign": ({"rr_eval_tab.py": [('r["delta_pct"] < 0 and r["p_holm_N"]', 'r["p_holm_N"]', 1)]}, [CODES]),
    "D8_p1_ignored": ({"rr_eval_dec.py": [('    if not p["П1"]:\n', "    if False:\n", 1)]}, [CODES, PREC]),
    # правило 5.5 (AC_DIAG.md, «Правило»)
    "R1_almost_unchanged_by_p1_only": ({"rr_eval_chg.py": [('if c["p1"] < P1_THR and c["S"] < S_THR:', 'if c["p1"] < P1_THR:', 1)]}, [FORM]),
    "R2_kappa_not_strict": ({"rr_eval_chg.py": [('c["kappa"] < K_THR', 'c["kappa"] <= K_THR', 1)]}, [FORM]),
    "R3_delta_nz_not_inclusive": ({"rr_eval_chg.py": [('c["delta"] <= 0.5 * c["nz"]', 'c["delta"] < 0.5 * c["nz"]', 1)]}, [FORM]),
    "R4_delta_zero_is_better": ({"rr_eval_chg.py": [('"лучше" if c["delta"] < 0', '"лучше" if c["delta"] <= 0', 1)]}, [FORM]),
    "R5_kappa_signed": ({"rr_eval_chg.py": [("abs(float(d.sum())) / ad", "float(d.sum()) / ad", 1)]}, [THREE]),
    "R6_p1_on_all_dates": ({"rr_eval_chg.py": [("x[act.astype(bool)]", "x", 1)]}, [CHG]),
    "R7_s_threshold_05": ({"rr_eval_chg.py": [('P1_THR, S_THR, K_THR, SMALL = 0.50, C.THR["У1-S"], 0.50, 0.01', "P1_THR, S_THR, K_THR, SMALL = 0.50, 0.5, 0.50, 0.01", 1)]}, [FORM]),
    "R8_small_5_percent": ({"rr_eval_chg.py": [("0.50, 0.01", "0.50, 0.05", 1)]}, [CHG]),
    "R9_nz_without_half": ({"rr_eval_chg.py": [("100.0 * 0.5 * float(np.mean(rv / Fb * x ** 2))", "100.0 * float(np.mean(rv / Fb * x ** 2))", 1)]}, [CHG]),
}


def _plant(name: str, edits: dict, tmp_path: Path) -> Path:
    base = SCRATCH if SCRATCH.parent.exists() else tmp_path
    d = base / ("eval_" + name)
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*.py"):
        f.unlink()
    for fname, lst in edits.items():
        src = (S18 / fname).read_text(encoding="utf-8")
        for old, new, cnt in lst:
            assert src.count(old) == cnt, "мутант %s: %r найдено %d раз, ожидалось %d" % (name, old, src.count(old), cnt)
            src = src.replace(old, new)
        (d / fname).write_text(src, encoding="utf-8")
    return d


def _run(d: Path, expected=None):
    """Подпроцесс pytest; для мутанта запускаются только названные тесты (`-k`), для контроля — весь набор."""
    env = {**os.environ, "RR_MUT_DIR": str(d)}
    sel = ["-k", " or ".join(sorted({t.split("[")[0] for t in expected}))] if expected else []
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rf", TESTS] + sel, cwd=ROOT, env=env, capture_output=True, text=True)


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """Все прогоны за раз, не более 2 процессов (лимит листа): {имя: CompletedProcess}."""
    from concurrent.futures import ThreadPoolExecutor
    tp = tmp_path_factory.mktemp("mut")
    jobs = {"honest": (_plant("honest", {"rr_eval.py": []}, tp), None)}
    jobs.update({n: (_plant(n, e, tp), x) for n, (e, x) in MUTANTS.items()})
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = {n: ex.submit(_run, d, x) for n, (d, x) in jobs.items()}
        return {n: f.result() for n, f in futs.items()}


@pytest.mark.skipif(bool(os.environ.get("RR_MUT_DIR")), reason="в режиме RR_MUT_DIR работает сам набор tests/test_s18_rr_eval.py")
class TestMutants:
    def test_honest_copy_passes_control(self, results):
        r = results["honest"]
        assert r.returncode == 0, r.stdout[-1500:]

    @pytest.mark.parametrize("name", sorted(MUTANTS))
    def test_mutant_is_caught_by_named_tests(self, name, results):
        _, expected = MUTANTS[name]
        r = results[name]
        assert r.returncode == 1, "мутант %s не пойман:\n%s" % (name, r.stdout[-1500:])
        failed = [ln for ln in r.stdout.splitlines() if ln.startswith("FAILED ")]
        for t in expected:
            assert any(("::" + t) in ln for ln in failed), "мутант %s: тест %s не упал; упали: %s" % (name, t, failed)
