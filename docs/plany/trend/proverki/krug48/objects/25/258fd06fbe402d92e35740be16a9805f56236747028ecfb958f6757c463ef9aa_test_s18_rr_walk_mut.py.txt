"""RR-CORE-T, мутации М3, М6, PIT S-RRKp, CLI (№ 187) на копиях `rr_walk.py` / `rr_walk_chk.py` через `RR_MUT_DIR`; М1 `rr_data.py` — через синтетику.
Мутант = копия исходника с точечной заменой (число вхождений проверяется); лежит в scratchpad/rr_mut/<имя>/ (или tmp_path).
Набор `tests/test_s18_rr_walk.py` (или `test_s18_rr_syn.py`) запускается подпроцессом с `RR_MUT_DIR` и обязан упасть на названных тестах; контроль силы (№ 184) — честная копия проходит (rc 0).
Основное дерево не правится."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
S18 = ROOT / "models_v2/s18"
WALK = "tests/test_s18_rr_walk.py"
SCRATCH = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/rr_mut")


def _did_check(rc, out, flag):
    """Тот же критерий, что `did_check` в test_s18_rr_walk.py: вход печатает «<flag>: ok» и rc 0 (молчание — не проверка, № 187)."""
    return rc == 0 and ("%s: ok" % flag) in out


CTX = ["test_ctx_trains_on_target_and_validates_on_real_rv"]
# имя: (файл, замены [(old, new, число)], набор тестов, -k, ожидаемые упавшие)
MUTANTS = {
    "M3a_validation_by_target": ("rr_walk.py", [('ctx.rv = b["x"]["rv"].to_numpy(float)', "ctx.rv = Dat.rv", 1)], WALK, "ctx_trains", CTX),
    "M3b_features_changed": ("rr_walk.py", [('    Dat = copy.copy(b["D"])\n', '    Dat = copy.copy(b["D"])\n    Dat.Hc = Dat.Hc * 1.001\n', 1)], WALK, "features_equal",
                             ["test_features_equal_s_rck_bitwise"]),
    "M6a_target_rv_scaled_1e7": ("rr_walk.py", [("else np.asarray(target, float)", "else np.asarray(target, float) * (1.0 + 1e-7)", 1)], WALK, "n1_target or n2_target",
                                 ["test_n1_target_equals_rv_gives_s_rck_bitwise", "test_n2_target_equals_rv_gives_s_rcd_bitwise"]),
    "M6b_rrd_assembled_as_rck": ("rr_walk.py", [('return RDW.assemble("rcd", ctx, parts, spec=KINDS[kind])', 'return W.assemble("rck", ctx, parts)', 1)], WALK, "n2_target",
                                 ["test_n2_target_equals_rv_gives_s_rcd_bitwise"]),
    "P1_month_p_date_of_month_end": ("rr_walk.py", [('D=pd.Timestamp(x["d"].iloc[a])', 'D=pd.Timestamp(x["d"].iloc[b - 1])', 1)], WALK, "rrkp or month_p",
                                     ["test_month_p_hands_fit_month_the_perm_ctx_of_its_own_date", "test_rrkp_month_ignores_corrupted_future_sessions_boevoy_path"]),
    "P2_month_p_without_permutation": ("rr_walk.py", [('ctx_of("rrkp", D=pd.Timestamp(x["d"].iloc[a]), target=target)', 'ctx_of("rrk", target=target)', 1)], WALK, "month_p",
                                       ["test_month_p_hands_fit_month_the_perm_ctx_of_its_own_date"]),
    "P3_perm_target_ignores_D": ("rr_walk.py", [('return RR.perm_target(b["x"], b["days"], D)', 'return RR.perm_target(b["x"], b["days"], pd.Timestamp("2026-11-10"))', 1)], WALK, "rrkp",
                                 ["test_rrkp_unclosed_pairs_keep_real_rv_and_closed_pairs_are_permuted"]),
    "M1_chat_with_current_day_syn": ("rr_data.py", [("out[i] = rv[i - W:i].sum() / rr[i - W:i].sum()", "out[i] = rv[i - W + 1:i + 1].sum() / rr[i - W + 1:i + 1].sum()", 1)],
                                     "tests/test_s18_rr_syn.py", "chat", ["test_world_chat_is_250_prior_sessions_and_about_one_over_1_1"]),
}

CLI_MUTANT = ("rr_walk_chk.py", 'if __name__ == "__main__":', "if False:")


def _plant(name: str, src_name: str, edits, tmp_path: Path) -> Path:
    base = SCRATCH if SCRATCH.parent.exists() else tmp_path
    d = base / name
    d.mkdir(parents=True, exist_ok=True)
    src = (S18 / src_name).read_text(encoding="utf-8")
    for old, new, cnt in edits:
        assert src.count(old) == cnt, "мутант %s: %r найдено %d раз, ожидалось %d" % (name, old, src.count(old), cnt)
        src = src.replace(old, new)
    (d / src_name).write_text(src, encoding="utf-8")
    return d


def _run(d: Path, tests: str, k: str):
    env = {**os.environ, "RR_MUT_DIR": str(d)}
    cmd = [sys.executable, "-W", "ignore", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rf", tests]
    return subprocess.run(cmd + (["-k", k] if k else []), cwd=ROOT, env=env, capture_output=True, text=True)


@pytest.mark.skipif(bool(os.environ.get("RR_MUT_DIR")), reason="в режиме RR_MUT_DIR работают сами наборы")
class TestMutants:
    @pytest.mark.parametrize("src_name,tests,k", [("rr_walk.py", WALK, "ctx_trains or features_equal or month_p or rrkp"), ("rr_data.py", "tests/test_s18_rr_syn.py", "chat")])
    def test_honest_copy_passes_control(self, src_name, tests, k, tmp_path):
        r = _run(_plant("honest_" + src_name[:-3], src_name, [], tmp_path), tests, k)
        assert r.returncode == 0, r.stdout[-1500:]

    @pytest.mark.parametrize("name", sorted(MUTANTS))
    def test_mutant_is_caught_by_named_tests(self, name, tmp_path):
        src_name, edits, tests, k, expected = MUTANTS[name]
        r = _run(_plant(name, src_name, edits, tmp_path), tests, k)
        assert r.returncode == 1, "мутант %s не пойман:\n%s" % (name, r.stdout[-1500:])
        failed = [ln for ln in r.stdout.splitlines() if ln.startswith("FAILED ")]
        for t in expected:
            assert any(("::" + t) in ln for ln in failed), "мутант %s: тест %s не упал; упали: %s" % (name, t, failed)

    def test_cli_mutant_entry_without_main_guard_is_caught(self, tmp_path):
        """№ 187: копия `rr_walk_chk.py` без блока `__main__` молча даёт rc 0 — судья входа (`did_check`) обязан её отвергнуть."""
        src_name, old, new = CLI_MUTANT
        d = _plant("CLI_no_main_guard", src_name, [(old, new, 1)], tmp_path)
        env = {**os.environ, "PYTHONPATH": str(ROOT)}
        r = subprocess.run([sys.executable, "-W", "ignore", str(d / src_name), "--check-pit"], cwd=ROOT, env=env, capture_output=True, text=True)
        assert r.returncode == 0 and r.stdout == "", "мутант должен быть молчаливым rc 0: %r" % r.stdout[-200:]
        assert not _did_check(r.returncode, r.stdout, "--check-pit")
        honest = subprocess.run([sys.executable, "-W", "ignore", str(S18 / src_name), "--check-pit"], cwd=ROOT, env=env, capture_output=True, text=True)
        assert _did_check(honest.returncode, honest.stdout, "--check-pit"), honest.stdout[-300:]
