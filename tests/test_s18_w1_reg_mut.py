"""W1-REG-T, мутации на копиях `w1_reg.py` через `W1_MUT_DIR` (контракт N — `W1_STAT_PLAN.md` разд. 5, единые 933 / 3571):
N = база + строки (старое правило), N = числу строк (№ 103), максимум по ключам (№ 178), запись до отказа (№ 174), перезапись реестра, проверка по позиции (№ 164), check пишет (№ 123).
Мутант = точечная замена (число вхождений проверяется); `test_s18_w1_reg.py` и `test_s18_w1_reg_chk.py` запускаются подпроцессом и обязаны упасть на названных тестах;
честная копия — контроль силы (rc 0, № 184). Основное дерево не правится."""
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "models_v2/s18/w1_reg.py"
TESTS = ["tests/test_s18_w1_reg.py", "tests/test_s18_w1_reg_chk.py"]
SCRATCH = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w1_mut")

KNOWN, REF, TAMP, SECOND = "test_register_known_answer", "test_refusals_before_any_write", "test_check_catches_tampering", "test_second_command_gets_same_n"
KEYBLK = '    if key in cp:\n        raise SystemExit("ключ %s уже есть в CHECKPOINT — регистрация отказана" % key)\n'
FMTBLK = '    if _dump(cp) != raw:\n        raise SystemExit("CHECKPOINT.json: формат не совпадает с indent 1 / sorted keys")\n'
MERGE = '    cp = json.loads(ckpt.read_text(encoding="utf-8"))     # слияние по свежему содержимому\n'
RET = "    return W1_BASE_N + W1_RES, W1_BASE_N, W1_BASE_NW + W1_RES_W, W1_BASE_NW\n"
NEXP = '    ok = ok and (k.get("n"), k.get("n_base"), k.get("n_wide"), k.get("n_wide_base")) == (W1_BASE_N + W1_RES, W1_BASE_N, W1_BASE_NW + W1_RES_W, W1_BASE_NW)\n'
W1N = "    n, nb, nw, wb = w1_n(cp, len(rows), key)"
CHK_K = "    k = cp.get(key_of(team)) or {}\n"
ROLE_CHK = '    bad += [] if k.get("roles") == roles else ["roles ключа ≠ REG.json"]\n'
MAXN = 'max(v["n"] for v in cp.values() if isinstance(v, dict) and "n" in v)'

MUTANTS = {
    "HONEST": ([], []),
    # N: старое последовательное правило (база + строки), N = числу строк (№ 103), максимум по ключам (№ 178)
    "N1_sequential_base_plus_rows": ([(RET, "    return W1_BASE_N + rows, W1_BASE_N, W1_BASE_NW + 2 * rows, W1_BASE_NW\n", 1)], [KNOWN, "test_n_does_not_depend", "test_w1_n_known"]),
    "N2_n_equals_row_count_n103": ([(RET, "    return rows, W1_BASE_N, W1_BASE_NW + W1_RES_W, W1_BASE_NW\n", 1)], [KNOWN, "test_n_does_not_depend"]),
    "N3_n_max_over_keys_n178": ([(W1N, "    n, nb, nw, wb = %s, 885, 3571, 3475" % MAXN, 1)], [KNOWN, SECOND]),
    "N4_check_recomputes_n_with_self_n178": ([(CHK_K, CHK_K + "    w1_n(cp, len(rows))\n", 1)], ["test_check_survives_full_reserve"]),
    "N5_check_n_from_max_over_keys": ([(CHK_K, CHK_K + '    k = {**k, "n": %s} if k else k\n' % MAXN, 1)], [KNOWN, SECOND]),
    "N6_check_n_not_verified": ([(NEXP, "", 1)], [TAMP + "[n-", TAMP + "[n_wide-", TAMP + "[n_sequential-", TAMP + "[n_equals_rows-", TAMP + "[n_base-", TAMP + "[n_wide_base-"]),
    "N7_base_rr_not_checked": ([('    if b.get("n") != W1_BASE_N or b.get("n_wide") != W1_BASE_NW:', "    if False:", 1)], [REF + "[rr_n_changed-", REF + "[rr_n_wide_changed-", REF + "[no_rr_key-"]),
    "N8_rows_range_not_checked": ([("    if not 1 <= rows <= W1_RMAX:", "    if False:", 1)], [REF + "[rows_9-", "test_w1_n_known"]),
    "N9_reserve_not_checked": ([("    if used + rows > W1_RES:", "    if False:", 1)], [REF + "[reserve_exceeded-", REF + "[reserve_sum_of_two-", "test_reserve_boundaries"]),
    "N10_reserve_counts_eval_keys": ([('n.startswith("S.W1.") and n.endswith(".registered") and n != key', 'n.startswith("S.W1.") and n != key', 1)], ["test_reserve_boundaries"]),
    "N11_reserve_counts_own_key": ([('.registered") and n != key', '.registered")', 1)], ["test_w1_n_known"]),
    "N12_reserve_off_by_one": ([("    if used + rows > W1_RES:", "    if used + rows >= W1_RES:", 1)], ["test_reserve_boundaries"]),
    "N13_plan_missing_allowed": ([("    if not PLAN.exists():", "    if False:", 1)], ["test_no_plan_file"]),
    "N14_roles_not_written": ([("roles=roles,", "roles={},", 1)], ["test_roles_known_answer", "test_diag_known_answer"]),
    "N15_role_not_validated": ([('        if r.get("role", "main") not in ROLES:', "        if False:", 1)], [REF + "[bad_role-"]),
    "N16_roles_not_checked": ([(ROLE_CHK, "", 1)], [TAMP + "[roles-", TAMP + "[roles_dict-"]),
    "N18_role_dict_loses_abl": ([('extra = {o: r[o] for o in OPT if o in r}', 'extra = {o: r[o] for o in ("role", "base") if o in r}', 1)], ["test_roles_known_answer"]),
    "N19_role_dict_always_string": ([('r["role"] if list(extra) == ["role"] else extra', 'r.get("role", "main")', 1)], ["test_roles_known_answer"]),
    "N20_role_string_always_dict": ([('r["role"] if list(extra) == ["role"] else extra', "extra", 1)], ["test_roles_known_answer"]),
    "D1_diag_not_counted_in_reserve": ([(W1N, '    n, nb, nw, wb = w1_n(cp, sum(1 for r in rows if "diag" not in str(roles.get(r[0], ""))), key)', 1)], ["test_diag_counts_against_reserve_41_plus_8_refused"]),
    "D2_diag_adds_to_n": ([("n=n, n_wide=nw,", 'n=n + sum(1 for v in roles.values() if "diag" in str(v)), n_wide=nw,', 1)], ["test_diag_known_answer_counts_in_reserve_and_not_in_n"]),
    "D3_diag_not_in_roles_list": ([('("main", "abl", "ctrl", "var", "diag")', '("main", "abl", "ctrl", "var")', 1)], ["test_roles_known_answer", "test_diag_known_answer"]),
    "D4_diag_dropped_from_ids_and_rows": ([("rows=len(rows), ids=[r[0] for r in rows],", 'rows=len(rows) - 1, ids=[r[0] for r in rows][:-1],', 1)], [KNOWN]),
    "D5_diag_row_not_in_registry": ([("for r in rows])[COLS].to_csv(", 'for r in rows if "diag" not in str(roles.get(r[0], ""))])[COLS].to_csv(', 1)], ["test_diag_known_answer"]),
    "N17_plan_sha_not_checked": ([('isinstance(k.get("plan_sha256"), str) and len(k["plan_sha256"]) == 64', "True", 1)], [TAMP + "[plan_sha_missing-"]),
    # запись до отказа (№ 174), перезапись реестра, потеря ключей
    "W1_outputs_not_refused": ([("    if _outs(out):\n", "    if False:\n", 1)], [REF + "[outs-", REF + "[outs_nested-"]),
    "W2_id_not_refused": ([("    if have:\n", "    if False:\n", 1)], [REF + "[id_in_trials-"]),
    "W3_key_not_refused": ([(KEYBLK, "", 1)], [REF + "[key-"]),
    "W4_key_refused_after_write": ([(KEYBLK, "", 1), (MERGE, KEYBLK + MERGE, 1)], [REF + "[key-"]),
    "W5_format_not_refused": ([(FMTBLK, "", 1)], [REF + "[fmt-", REF + "[fmt_unsorted-"]),
    "W6_format_refused_after_write": ([(FMTBLK, "", 1), (MERGE, FMTBLK + MERGE, 1)], [REF + "[fmt-"]),
    "W7_card_sha_not_checked": ([('    if m.get("card_sha256") != _sha(card):', "    if False:", 1)], [REF + "[card-"]),
    "W8_dup_id_in_manifest_not_refused": ([("    if len(set(ids)) != len(ids):", "    if False:", 1)], [REF + "[dup_id-"]),
    "W9_trials_overwritten": ([('trials.open("a",', 'trials.open("w",', 1)], [KNOWN]),
    "W10_other_keys_dropped": ([("tmp.write_text(_dump(cp),", "tmp.write_text(_dump({key: cp[key]}),", 1)], [KNOWN]),
    "W11_prior_sha_other_bytes": ([("hashlib.sha256(prior).hexdigest()", 'hashlib.sha256(prior + b"x").hexdigest()', 1)], [KNOWN]),
    "W12_stamp_per_call_row": ([("dict(zip(COLS, (*r, now)))", "dict(zip(COLS, (*r, now_text())))", 1)], [KNOWN]),
    "W13_field_check_weakened": ([(" or any(not isinstance(r[f], str) or not r[f].strip() for f in FIELDS + tuple(o for o in OPT if o in r))", "", 1)], [REF + "[empty_field-", REF + "[nonstr_field-", REF + "[empty_base-"]),
    "W14_team_not_checked": ([("    if team not in TEAMS:", "    if False:", 1)], [REF + "[team-"]),
    "W15_extra_field_allowed": ([(" or set(r) - set(FIELDS) - set(OPT)", "", 1)], [REF + "[extra_field-"]),
    # check: по id, не по позиции (№ 164); подмены
    "P1_rows_by_tail_position": ([('got = cur[cur["id"].isin([r[0] for r in rows])]', "got = cur.tail(len(rows))", 1)], ["test_check_is_by_id_not_by_position"]),
    "P2_compare_by_position": ([("if tuple(f) != by[i][1:]]", "if tuple(f) != rows[0][1:]]", 1)], [TAMP + "[formula-", TAMP + "[name-"]),
    "T1_status_not_compared": ([("if tuple(f) != by[i][1:]]", "if False]", 1)], [TAMP + "[status-", TAMP + "[formula-"]),
    "T2_prior_not_checked": ([('if "prior_bytes" in k and', 'if False and "prior_bytes" in k and', 1)], [TAMP + "[prior-"]),
    # эквивалентный мутант (не включён): снятие «registered_at не одна» не меняет вердикт — то же условие дублирует `[k.get("registered_at")] == reg` в _key_bad
    "T4_row_count_not_checked": ([('    if len(got) != len(rows) or got["id"].duplicated().any():', "    if False:", 1)], [TAMP + "[missing-", TAMP + "[dup-"]),
    "T5_card_in_key_not_checked": ([('k.get("card_sha256") == _sha(card)', "True", 1)], [TAMP + "[card_in_key-"]),
    "T6_reg_sha_not_checked": ([('k.get("reg_sha256") == reg_sha', "True", 1)], [TAMP + "[reg_in_key-", TAMP + "[reg_file-"]),
    "T7_outputs_time_not_checked": ([("bool(ps and not t <", "bool(False and ps and not t <", 1)], [TAMP + "[out_older-"]),
    "T8_eval_time_not_checked": ([("kt is None or t < kt", "True", 1)], [TAMP + "[eval_key_earlier-"]),
    "T9_check_writes": ([("    cur = _read(trials)\n    got", '    trials.write_bytes(trials.read_bytes() + b"\\n")\n    cur = _read(trials)\n    got', 1)], ["test_check_is_read_only"]),
    "T10_require_inverted": ([('    if cfg not in set(_read(trials)["id"]):', '    if cfg in set(_read(trials)["id"]):', 1)], ["test_require"]),
}


def _plant(name: str, edits, tmp_path: Path) -> Path:
    d = (SCRATCH if SCRATCH.parent.exists() else tmp_path) / ("reg_" + name)
    d.mkdir(parents=True, exist_ok=True)
    src = SRC.read_text(encoding="utf-8")
    for old, new, cnt in edits:
        assert src.count(old) == cnt, "мутант %s: %r найдено %d раз, ожидалось %d" % (name, old[:60], src.count(old), cnt)
        src = src.replace(old, new)
    (d / "w1_reg.py").write_text(src, encoding="utf-8")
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
        assert r.returncode == 0, r.stdout[-1500:]       # контроль силы: честная копия проходит (№ 184)
        return
    assert r.returncode != 0, "мутант %s не пойман" % name
    for t in must:
        pat = t[:-1] + "]" if t.endswith("-") else t         # "[имя-" = параметризованный id "[имя]"
        assert any(l.startswith("FAILED") and pat in l for l in r.stdout.splitlines()), "мутант %s: тест %s не упал\n%s" % (name, t, r.stdout[-1500:])
