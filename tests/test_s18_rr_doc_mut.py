"""RR-DOC-T, мутация М12 (подменённое число или подпись ряда, «лучше / хуже», знак Δ; № 125, 182 б), запреты «замена S-RCK» в любом регистре (№ 187), «подтверждено» вне условия, число, вписанное в генератор (№ 151)
на копиях `rr_doc.py`, `rr_doc_sec.py`, `rr_doc_chk.py` через `RR_MUT_DIR` (подпроцесс). В каталог мутанта кладутся копии ВСЕХ трёх файлов (сканер `p_source` читает файлы рядом с собой); мутант = точечная замена
(число вхождений проверяется). Набор `tests/test_s18_rr_doc.py` обязан упасть именно на названных тестах; честная копия — контроль силы (rc 0, № 184). Основное дерево не правится; копии — в scratchpad `rr_mut/doc_*`."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
S18 = ROOT / "models_v2/s18"
TESTS = "tests/test_s18_rr_doc.py"
FILES = ("rr_doc_sec.py", "rr_doc.py", "rr_doc_chk.py")
SCRATCH = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/rr_mut")

FORB = "test_forbidden_phrase_any_case_is_caught"
CONF = "test_confirmed_outside_condition_is_flagged_only_when_not_dec1"
VERD = "test_sign_of_delta_in_stats_table_and_verdict_column"
FORGE_T = "test_consistent_forgery_of_decision_table_and_key_is_caught_on_texts"
FORGE_F = "test_consistent_forgery_in_files_is_caught_by_check"
CSVN = "test_m12_substituted_csv_number_is_caught_by_check"
SUBST = "test_m12_substituted_report_is_caught"
NUMS = "test_numbers_in_report_equal_tables_independently"
LABELS = "test_series_labels_belong_to_their_rows"
LINES = "test_first_two_lines_and_sections"
TYPED = "test_generator_has_no_typed_decimal_numbers"
HONEST = "test_honest_check_is_empty_and_reads_only"
REG = "test_registry_checks"
REF = 'return D.dec_rows(d["tb"], d["gd"], d["st"], CH.texts(d["chg"]), bool(d["key"].get("p1"))).set_index("id")'
SHA = 'bad = ["sha %s ≠ ключу S.RR.eval" % n for n, v in k["outputs"].items() if not (rep / n).exists() or _sha(rep / n) != v]'

# имя -> ({файл: [(old, new, count)]}, [тесты, которые обязаны упасть])
MUTANTS = {
    # запреты (№ 187)
    "W1_banned_case_sensitive": ({"rr_doc_chk.py": [("if re.search(p, body, re.IGNORECASE)]", "if re.search(p, body)]", 1)]}, [FORB]),
    "W2_replace_srck_pattern_removed": ({"rr_doc_chk.py": [('r"замена\\s+S-RCK", r"заменить\\s+S-RCK", ', "", 1)]}, [FORB]),
    "W3_bare_confirmed_case_sensitive": ({"rr_doc_chk.py": [('(?! \\(p Холма)", re.IGNORECASE)', '(?! \\(p Холма)")', 1)]}, [CONF]),
    "W4_bare_confirmed_not_checked": ({"rr_doc_chk.py": [("and BARE.search(body)", "and False", 1)]}, [CONF]),
    "W5_independent_confirmation_allowed": ({"rr_doc_chk.py": [('r"(?<!не )независимое подтверждение", ', "", 1)]}, [FORB]),
    # М12 в проверке: подмены готового отчёта / таблиц / ключа
    "C1_verdict_not_checked": ({"rr_doc_chk.py": [("def p_verdict(d: dict) -> list:\n", "def p_verdict(d: dict) -> list:\n    return []\n", 1)]}, [VERD]),
    "C2_decision_not_derived_from_tables": ({"rr_doc_chk.py": [(REF, 'return d["dec"]', 1)]}, [FORGE_T]),      # файловый FORGE_F мутант не роняет: `check` автора ещё и сам подкладывает мутанты — запасной рубеж
    "C3_sha_of_tables_not_checked": ({"rr_doc_chk.py": [(SHA, "bad = []", 1)]}, [CSVN]),
    "C4_rebuild_not_compared": ({"rr_doc_chk.py": [('["отчёт ≠ пересборке из таблиц и ключей"] * (txt != DOC.build(d))', '["отчёт ≠ пересборке из таблиц и ключей"] * False', 1)]}, [SUBST + "[weak-delta_number]", SUBST + "[weak-delta_sign]", SUBST + "[weak-qlike_number]", SUBST + "[weak-series_label]", SUBST + "[strong-delta_number]"]),
    "C5_registry_not_checked": ({"rr_doc_chk.py": [("def p_reg(d: dict) -> list:\n", "def p_reg(d: dict) -> list:\n    return []\n", 1)]}, [REG]),
    # М12 в генераторе (отчёт и пересборка согласованы; ловит только независимая сверка с CSV)
    "G1_sign_of_delta_in_hyp_table": ({"rr_doc_sec.py": [('num(r["delta_pct"], "%+.4f"), _ci(r["lo90"], r["hi90"]), num(r["p_dm"]', 'num(-r["delta_pct"], "%+.4f"), _ci(r["lo90"], r["hi90"]), num(r["p_dm"]', 1)]}, [NUMS]),
    "G2_verdict_hardcoded_better": ({"rr_doc_sec.py": [('T.verdict(r["delta_pct"], r["p_holm_N"], r["p_spa_c"], r["base"])]', '"лучше %s; подтверждено" % r["base"]]', 1)]}, [NUMS]),
    "G3_labels_swapped": ({"rr_doc_sec.py": [('"S-RRKl": "S-RRKl (контроль', '"S-RRKl": "S-RRKp (контроль', 1)]}, [LABELS]),
    "G4_answer_hardcoded_in_section": ({"rr_doc_sec.py": [('% d["dec"].loc["ответ Ж-273", "value"], "",', '% "да", "",', 1)]}, [LINES]),
    "G5_answer_hardcoded_in_line2": ({"rr_doc.py": [('dec.loc["ответ Ж-273", "value"], dec.loc["RR-DEC", "value"]', '"да", dec.loc["RR-DEC", "value"]', 1)]}, [LINES]),
    "G6_sign_of_delta_in_line2": ({"rr_doc.py": [('S.num(r["delta_pct"], "%+.4f")', 'S.num(-r["delta_pct"], "%+.4f")', 1)]}, [LINES]),
    "G7_sign_of_separate_effect": ({"rr_doc_sec.py": [('num(sep["delta_pct"], "%+.4f"), _ci(sep["lo90"], sep["hi90"])', 'num(-sep["delta_pct"], "%+.4f"), _ci(sep["lo90"], sep["hi90"])', 1)]}, [LINES]),
    "G8_qlike_of_wrong_series": ({"rr_doc_sec.py": [('r = [LBL[k], num(tb.at[k, "qlike"], "%.6f")]', 'r = [LBL[k], num(tb.at["K1", "qlike"], "%.6f")]', 1)]}, [NUMS, LABELS]),
    "G9_typed_number_in_generator": ({"rr_doc_sec.py": [('"Не утверждается: перенос', '"Не утверждается (порог 0,5301): перенос', 1)]}, [TYPED, HONEST]),
}


def _plant(name: str, edits: dict, tmp_path: Path) -> Path:
    base = SCRATCH if SCRATCH.parent.exists() else tmp_path
    d = base / ("doc_" + name)
    d.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        src = (S18 / f).read_text(encoding="utf-8")
        for old, new, cnt in edits.get(f, []):
            assert src.count(old) == cnt, "мутант %s: %r найдено %d раз, ожидалось %d" % (name, old, src.count(old), cnt)
            src = src.replace(old, new)
        (d / f).write_text(src, encoding="utf-8")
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
    jobs = {"honest": (_plant("honest", {}, tp), None)}
    jobs.update({n: (_plant(n, e, tp), x) for n, (e, x) in MUTANTS.items()})
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = {n: ex.submit(_run, d, x) for n, (d, x) in jobs.items()}
        return {n: f.result() for n, f in futs.items()}


@pytest.mark.skipif(bool(os.environ.get("RR_MUT_DIR")), reason="в режиме RR_MUT_DIR работает сам набор tests/test_s18_rr_doc.py")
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
