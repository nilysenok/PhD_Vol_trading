"""W1-GUARD-T, мутации на копиях `w1_guard.py` через `W1_MUT_DIR`: скан не ловит запись в чужой путь / импорт чужой команды / `np.roll` / запрещённые литералы;
compare не ловит изменение, исчезновение, новый файл; снимок теряет файлы. `tests/test_s18_w1_guard.py` — подпроцессом; обязан упасть на названных тестах; честная копия — rc 0 (№ 184)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "models_v2/s18/w1_guard.py"
TESTS = ["tests/test_s18_w1_guard.py"]
SCRATCH = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w1_mut")
C, GD, CMP = "test_scan_catches[", "test_scan_lets_legitimate_through[", "test_compare_catches_change_on_copy["
BANNED = 'BANNED = re.compile(r"CHECKPOINT|ALL_TRIALS|STATUS\\.md|resheniya|python3? -c")'
WRITE_IF = "            if not (_own(x, u) or _names(t) & own or (_names(t) & params and not re.search("
ALL_WR = ["to_parquet_foreign", "to_csv_foreign", "open_w_foreign", "write_text_foreign", "np_save", "shutil_copy", "other_team_dir", "foreign_via_var", "open_positional_wb"]

MUTANTS = {
    "HONEST": ([], []),
    "S1_roll_not_caught": ([('n.attr == "roll"', "n.attr == 'nonexistent'", 1)], [C + "np_roll]", C + "series_roll]"]),
    "S2_foreign_import_not_caught": ([("and m[1] != x.lower()]", "and False]", 1)], [C + "import_other_team_from]", C + "import_other_team_module]", C + "import_other_team_from_mod]", C + "import_alias_pkg]"]),
    "S3_own_import_flagged": ([("and m[1] != x.lower()]", "and True]", 1)], [GD + "own_import]"]),
    "S4_foreign_write_not_caught": ([(WRITE_IF, "            if False and not (_own(x, u) or _names(t) & own or (_names(t) & params and not re.search(", 1)], [C + n + "]" for n in ALL_WR]),
    "S5_own_always_true": ([('    return ("W1/" + x) in text or ("w1/" + x.lower()) in text', "    return True", 1)], [C + "to_parquet_foreign]", C + "other_team_dir]", C + "open_w_foreign]"]),
    "S6_own_ignores_team_letter": ([('("W1/" + x) in text', '"W1/" in text', 1)], [C + "other_team_dir]"]),
    "S7_param_exempt_any_path": ([(' and not re.search(r"[\\"\']/?(data|docs)/", u)', "", 1)], [C + "param_with_data_literal]"]),
    "S8_open_mode_only_w": ([('any(m in str(mode.value) for m in "wax")', 'any(m in str(mode.value) for m in "w")', 1)], [C + "open_mode_kw]"]),
    "S9_literals_not_checked": ([("and BANNED.search(n.value):", "and False:", 1)], [C + n + "]" for n in ("literal_checkpoint", "literal_all_trials", "literal_status", "literal_resheniya", "python_dash_c")]),
    "S10_checkpoint_literal_dropped": ([(BANNED, 'BANNED = re.compile(r"ALL_TRIALS|STATUS\\.md|resheniya|python3? -c")', 1)], [C + "literal_checkpoint]"]),
    "S11_python_c_dropped": ([(BANNED, 'BANNED = re.compile(r"CHECKPOINT|ALL_TRIALS|STATUS\\.md|resheniya")', 1)], [C + "python_dash_c]"]),
    "S12_write_text_not_a_write": ([('WRITES = {"to_parquet", "to_csv", "write_text", "write_bytes",', 'WRITES = {"to_parquet", "to_csv", "write_bytes",', 1)], [C + "write_text_foreign]", C + "param_with_data_literal]"]),
    "S13_empty_scan_ok": ([('+ ([] if fs else ["нет модулей w%s_*.py (скан пуст)" % x.lower()])', "+ []", 1)], ["test_scan_empty_team_dir_and_bad_team"]),
    "S14_str_replace_flagged": ([("(f.value if len(c.args) == 1 else None)", "(f.value if len(c.args) >= 1 else None)", 1)], [GD + "str_replace]"]),
    "C1_modified_not_caught": ([("if k in new and old[k] != new[k]]", "if False]", 1)], [CMP + "modified]", CMP + "ckpt_modified]", CMP + "module_modified]", CMP + "trials_modified]", "test_compare_pure_function_known_answer"]),
    "C2_deleted_not_caught": ([('["исчез: %s" % k for k in old if k not in new]', "[]", 1)], [CMP + "deleted]", "test_compare_pure_function_known_answer"]),
    "C3_new_not_caught": ([('["новый в охраняемом каталоге: %s" % k for k in new if k not in old]', "[]", 1)], [CMP + "new_in_dir]", CMP + "new_guarded_module]", "test_compare_pure_function_known_answer"]),
    "C4_ds_store_not_ignored": ([(' and p.name != ".DS_Store"', "", 1)], ["test_compare_ignores_own_team_files_and_ds_store"]),
    "C5_checkpoint_files_not_guarded": ([("+ [p for p in FILES if p.exists()]", "", 1)], ["test_snapshot_content_and_unchanged_compare", CMP + "ckpt_modified]", CMP + "trials_modified]"]),
    "C6_modules_not_guarded": ([("if p.name.startswith(MODS)]", "if False]", 1)], ["test_snapshot_content_and_unchanged_compare", CMP + "module_modified]"]),
    "C7_snapshot_hash_wrong": ([("return hashlib.sha256(p.read_bytes()).hexdigest()", "return hashlib.sha256(p.name.encode()).hexdigest()", 1)], ["test_snapshot_content_and_unchanged_compare", CMP + "modified]"]),
    "C8_compare_rc_zero": ([('        return 1 if bad else 0\n    if "--team" in argv:', '        return 0\n    if "--team" in argv:', 1)], ["test_main_snapshot_compare_roundtrip_and_rc"]),
    "C9_compare_with_fresh_snapshot": ([('compare(json.loads(f.read_text(encoding="utf-8")), snapshot())', "compare(snapshot(), snapshot())", 1)], ["test_main_snapshot_compare_roundtrip_and_rc"]),
}


def _plant(name: str, edits, tmp_path: Path) -> Path:
    d = (SCRATCH if SCRATCH.parent.exists() else tmp_path) / ("guard_" + name)
    d.mkdir(parents=True, exist_ok=True)
    src = SRC.read_text(encoding="utf-8")
    for old, new, cnt in edits:
        assert src.count(old) == cnt, "мутант %s: %r найдено %d раз, ожидалось %d" % (name, old[:60], src.count(old), cnt)
        src = src.replace(old, new)
    (d / "w1_guard.py").write_text(src, encoding="utf-8")
    return d


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutant_is_caught(name, tmp_path):
    edits, must = MUTANTS[name]
    d = _plant(name, edits, tmp_path)
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rf", *TESTS], cwd=ROOT, env={**os.environ, "W1_MUT_DIR": str(d)}, capture_output=True, text=True)
    if name == "HONEST":
        assert r.returncode == 0, r.stdout[-1500:]
        return
    assert r.returncode != 0, "мутант %s не пойман" % name
    for t in must:
        assert any(l.startswith("FAILED") and t in l for l in r.stdout.splitlines()), "мутант %s: тест %s не упал\n%s" % (name, t, r.stdout[-1500:])
