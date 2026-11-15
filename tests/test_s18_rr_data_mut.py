"""RR-DATA-T, мутации М1, М4, М5, М10, М11 (S_RR_SPEC разд. 8) на копиях `rr_data.py` через `RR_MUT_DIR`.
Мутант = копия исходника с точечной заменой (число вхождений проверяется: промах замены — ошибка теста, не «пойманный» мутант),
лежит в scratchpad/rr_mut/<имя>/ (или tmp_path); `tests/test_s18_rr_data.py` запускается подпроцессом с `RR_MUT_DIR` и обязан упасть именно на названных тестах.
Контроль силы (№ 184): незамутнённая копия (`honest`) тем же способом обязана пройти (rc 0). Основное дерево не правится."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "models_v2/s18/rr_data.py"
TESTS = "tests/test_s18_rr_data.py"
SCRATCH = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/rr_mut")

PERM_K = "(d.index.year == y) & (d.index <= D_) & np.isfinite(delta.to_numpy())]"
MUTANTS = {
    "M1_chat_with_current_day": (
        [("out[i] = rv[i - W:i].sum() / rr[i - W:i].sum()", "out[i] = rv[i - W + 1:i + 1].sum() / rr[i - W + 1:i + 1].sum()", 1)],
        ["test_chat_definition_window_strictly_before", "test_chat_ignores_current_day_in_frame", "test_frame_chat_and_s_slow_follow_definition", "test_pit_corruption_from_session_s"]),
    "M4_chat_not_applied": (
        [('"rv_star": ch * rr', '"rv_star": rr', 1)],
        ["test_rv_star_is_chat_times_rr_bitwise", "test_targets_known_answer_and_refusals"]),
    "M5a_perm_unclosed_sessions": (
        [(PERM_K, "(d.index.year == y) & np.isfinite(delta.to_numpy())]", 1)],
        ["test_perm_closed_pairs_get_only_closed_deltas_of_own_year", "test_perm_matches_independent_oracle"]),
    "M5b_perm_across_years": (
        [(PERM_K, "(d.index <= D_) & np.isfinite(delta.to_numpy())]", 1)],
        ["test_perm_closed_pairs_get_only_closed_deltas_of_own_year", "test_perm_matches_independent_oracle"]),
    "M5c_perm_np_roll": (
        [('np.random.default_rng([y, int(D_.strftime("%Y%m%d"))]).permutation(len(k))', "np.roll(np.arange(len(k)), 1)", 1)],
        ["test_perm_is_random_permutation_not_cyclic_shift_and_depends_on_seed", "test_perm_matches_independent_oracle"]),
    "M5d_perm_touches_unclosed_pairs": (
        [("sel = np.flatnonzero((tp.year == y) & (tp <= D_))", "sel = np.flatnonzero(tp.year == y)", 1)],
        ["test_perm_unclosed_pairs_keep_real_rv_contract", "test_perm_matches_independent_oracle"]),
    "M10_rr_without_interbar": (
        [("for a in (p, g)]", "for a in (p, g * 0.0)]", 1)],
        ["test_known_answer_three_bars", "test_from_bars_equals_independent_oracle"]),
    "M11_s_slow_with_current_day": (
        [("out[i] = lr[i - W:i].mean()", "out[i] = lr[i - W + 1:i + 1].mean()", 1)],
        ["test_slow_mean_window_strictly_before", "test_chat_ignores_current_day_in_frame", "test_frame_chat_and_s_slow_follow_definition", "test_pit_corruption_from_session_s"]),
}


def _plant(name: str, edits, tmp_path: Path) -> Path:
    base = SCRATCH if SCRATCH.parent.exists() else tmp_path
    d = base / name
    d.mkdir(parents=True, exist_ok=True)
    src = SRC.read_text(encoding="utf-8")
    for old, new, cnt in edits:
        assert src.count(old) == cnt, "мутант %s: %r найдено %d раз, ожидалось %d" % (name, old, src.count(old), cnt)
        src = src.replace(old, new)
    (d / "rr_data.py").write_text(src, encoding="utf-8")
    return d


def _run(d: Path):
    env = {**os.environ, "RR_MUT_DIR": str(d)}
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rf", TESTS], cwd=ROOT, env=env, capture_output=True, text=True)


@pytest.mark.skipif(bool(os.environ.get("RR_MUT_DIR")), reason="в режиме RR_MUT_DIR работает сам набор tests/test_s18_rr_data.py")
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
