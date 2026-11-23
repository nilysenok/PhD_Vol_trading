"""UE, Т-В, изоляция (№ 43/52, 204 г): `w15_bound.TOL_THR = 1e9` живёт только внутри `tol()` и не протекает в соседние тесты; боевые CHECKPOINT / ALL_TRIALS / ряды UE / документы допуска не менялись;
seeds тестов Т-В — 49400…49499; мутанты и временные корни — вне репозитория. В файле нет autouse-подмены `TOL_THR`: он проверяет настоящее значение после остальных тестов процесса."""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_due_eval_helpers import MUT_DIR, ROOT, lres, make_root, synth, tol  # noqa: E402
from s18_due_helpers import guard_snapshot  # noqa: E402
from models_v2.s18 import due_eval_t as T  # noqa: E402
from models_v2.s18 import w15_bound as B  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


@pytest.fixture(scope="module", autouse=True)
def guard_real():
    before = guard_snapshot()
    yield
    assert guard_snapshot() == before


def test_tol_thr_has_default_value_outside_tol():
    assert B.TOL_THR == 1e-9


def test_tol_restores_value_also_on_exception():
    with pytest.raises(RuntimeError):
        with tol():
            assert B.TOL_THR == 1e9
            raise RuntimeError("x")
    assert B.TOL_THR == 1e-9


def test_synthetic_world_is_refused_by_strict_thresholds_outside_tol():
    s = synth()
    assert B.TOL_THR == 1e-9
    with pytest.raises(ValueError):
        T.bound_rows(s["ls"], s["F"], s["tp"], 1101)                                                  # без подмены пороги разд. 5.1 не сходятся — подмена нужна и изолирована


def test_cached_results_do_not_depend_on_leaked_state():
    lres()
    assert B.TOL_THR == 1e-9


def test_helper_dirs_outside_repo_and_seeds_in_range():
    assert ROOT not in MUT_DIR.parents and MUT_DIR != ROOT
    nums = []
    for f in sorted(Path(__file__).parent.glob("test_s18_due_eval*.py")) + sorted(Path(__file__).parent.glob("test_s18_due_doc*.py")) + [Path(__file__).parent / "s18_due_eval_helpers.py"]:
        nums += [int(x) for x in re.findall(r"\b49\d{3}\b", f.read_text(encoding="utf-8"))]
    assert nums and all(49400 <= v <= 49499 for v in nums), sorted(set(nums))


def test_no_ue_series_or_outputs_created_in_repo():
    out = ROOT / "data/regen/harj_struct/DRE/UE"
    assert not out.exists() or not list(out.glob("UE-*.parquet"))
    assert not list((ROOT / "docs/otchety/harj_struct/DRE/UE").glob("UE_*"))


def test_make_root_is_under_given_tmp_only(tmp_path):
    ps = make_root(tmp_path / "r")
    assert tmp_path in ps.root.parents and ROOT not in ps.root.parents
