"""UE, Т-В, `due_eval.write / check / main` на синтетическом корне (STAT_PLAN разд. 10): без ключа `S.UE.eval` — отказ до записи (№ 123, 174); запись шести CSV и отчёта, CHECKPOINT / ALL_TRIALS
побайтно прежние; повтор без изменений; файл с иным содержимым — отказ до записи; `--check` ничего не пишет (снимок каталога, № 204 г) и краснеет на подмене числа в CSV, в отчёте,
в согласованной подмене таблицы и ключа (№ 182 б). Мутанты — копии `due_eval` в scratchpad."""
import functools
import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_due_eval_helpers import make_L, make_root, mutant, snap, tol  # noqa: E402
from s18_due_helpers import guard_snapshot  # noqa: E402
from models_v2.s18 import due_doc as DOC  # noqa: E402
from models_v2.s18 import due_eval as EV  # noqa: E402
from models_v2.s18 import due_rule as UR  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
CSV = ["UE_MAIN.csv", "UE_BOUND.csv", "UE_ACT.csv", "UE_COEF.csv", "UE_YEARS.csv", "UE_ANSWERS.csv"]
KEEP = ("CHECKPOINT.json", "ALL_TRIALS.csv")


@pytest.fixture(scope="module", autouse=True)
def guard_real():
    before = guard_snapshot()
    yield
    assert guard_snapshot() == before


@pytest.fixture(autouse=True)
def _tol():
    with tol():
        yield


def refuses(f) -> bool:
    try:
        f()
    except SystemExit:
        return True
    return False


def fixed(tmp):
    ps = make_root(tmp / "r")
    return ps, make_L(), ps.root


def test_write_without_key_refuses_before_any_write(tmp_path):
    ps, L, root = fixed(tmp_path)
    del L["cp"]["S.UE.eval"]
    before = snap(root)
    assert refuses(lambda: EV.write(ps, L)) and snap(root) == before and not list(ps.doc.glob("UE_*"))


def test_write_then_repeat_then_check_known_files(tmp_path):
    ps, L, root = fixed(tmp_path)
    before = snap(root)
    res = EV.write(ps, L)
    after = snap(root)
    assert sorted(set(after) - set(before)) == sorted("docs/otchety/harj_struct/DRE/UE/" + n for n in CSV + ["UE_REPORT.md"])
    assert {k: v for k, v in after.items() if k in before} == before                                  # CHECKPOINT / ALL_TRIALS / ADMIT побайтно прежние
    for n, v in zip(CSV, ("ue-main-1", "ue-bound-1", "ue-act-1", "ue-coef-1", "ue-years-1", "ue-answers-1")):
        head = (ps.doc / n).read_text(encoding="utf-8").split("\n")[0]
        assert head.startswith("# %s · %s · статус: разведочный пилот" % (v, n))
    assert pd.read_csv(ps.doc / "UE_ANSWERS.csv", comment="#")["q"].tolist() == [1, 2, 3]
    EV.write(ps, L)
    assert snap(root) == after                                                                        # повтор — без изменений
    assert EV.check(ps, L) == [] and snap(root) == after                                              # check не пишет и OK
    assert res["N"] == 1101


def test_write_existing_other_content_refuses_and_writes_nothing_else(tmp_path):
    ps, L, root = fixed(tmp_path)
    (ps.doc / "UE_BOUND.csv").write_text("# чужое\n", encoding="utf-8")
    before = snap(root)
    assert refuses(lambda: EV.write(ps, L)) and snap(root) == before


def test_write_refuses_on_series_sha_mismatch(tmp_path):
    ps, L, root = fixed(tmp_path)
    L["cp"]["S.UE.eval"]["series_sha256"] = {}
    before = snap(root)
    assert refuses(lambda: EV.write(ps, L)) and snap(root) == before


# ---------- check ----------

@functools.lru_cache(maxsize=None)
def template() -> Path:
    """Один записанный корень на процесс (запись — 3 с); тесты берут копию."""
    r = Path(tempfile.mkdtemp(prefix="due_tv_wr_")) / "r"
    EV.write(make_root(r), make_L())
    return r


def written(tmp_path):
    root = tmp_path / "r"
    shutil.copytree(template(), root)
    return UR.Paths(root), make_L(), root


def sub_number(p: Path, old: str, new: str) -> None:
    t = p.read_text(encoding="utf-8")
    assert old in t
    p.write_text(t.replace(old, new, 1), encoding="utf-8")


def test_check_catches_substituted_number_in_csv(tmp_path):
    ps, L, root = written(tmp_path)
    v = float(pd.read_csv(ps.doc / "UE_MAIN.csv", comment="#").loc[0, "delta_pct"])                  # Δ % первой строки (R1)
    sub_number(ps.doc / "UE_MAIN.csv", "%.12g" % v, "%.12g" % (v + 0.001))
    assert any("UE_MAIN.csv" in b for b in EV.check(ps, L))


@pytest.mark.parametrize("old,new", [("−", "+"), ("h лучше", "h хуже"), ("значимо и после", "не значимо и после"), ("Δ", "δ"), ("да, значимо", "нет, значимо")])
def test_check_catches_substituted_word_or_sign_in_report(tmp_path, old, new):
    ps, L, root = written(tmp_path)
    p = ps.doc / "UE_REPORT.md"
    t = p.read_text(encoding="utf-8")
    assert old in t                                                                                   # в синтетическом мире слово есть (иначе тест ничего не подменял бы)
    p.write_text(t.replace(old, new, 1), encoding="utf-8")
    assert EV.check(ps, L)


def test_check_catches_consistent_substitution_of_table_and_key(tmp_path):
    """№ 182 б: подмена CSV вместе с sha в ключе outputs_sha256 — всё равно красный (файл ≠ пересчёту из рядов)."""
    ps, L, root = written(tmp_path)
    sub_number(ps.doc / "UE_ANSWERS.csv", "да", "нет")
    L["cp"]["S.UE.eval"]["outputs_sha256"] = {n: hashlib.sha256((ps.doc / n).read_bytes()).hexdigest() for n in CSV}
    assert any("UE_ANSWERS.csv" in b for b in EV.check(ps, L))


def test_check_catches_key_outputs_sha_mismatch_and_missing_report(tmp_path):
    ps, L, root = written(tmp_path)
    L["cp"]["S.UE.eval"]["outputs_sha256"] = {"UE_MAIN.csv": "0" * 64}
    assert any("sha ≠ ключу" in b for b in EV.check(ps, L))
    (ps.doc / "UE_REPORT.md").unlink()
    assert any("UE_REPORT.md" in b for b in EV.check(ps, L))


def test_check_reads_only_snapshot_and_honest_returns_empty(tmp_path):
    ps, L, root = written(tmp_path)
    before = snap(root)
    assert EV.check(ps, L) == [] and snap(root) == before


CHECK_MUT = [("check пишет посторонний файл в каталог", "    before, bad = _snap(ps), []\n    res", "    before, bad = _snap(ps), []\n    (ps.doc / \"UE_STRAY.csv\").write_text(\"x\")\n    res"),
             ("check пишет в CHECKPOINT", "    before, bad = _snap(ps), []\n    res", "    before, bad = _snap(ps), []\n    ps.ckpt.write_text(ps.ckpt.read_text() + \" \")\n    res"),
             ("check не сверяет файл с пересчётом", "if not p.exists() or p.read_text(encoding=\"utf-8\") != s:", "if not p.exists():")]


@pytest.mark.parametrize("name,old,new", CHECK_MUT, ids=[m[0] for m in CHECK_MUT])
def test_check_mutants_caught(tmp_path, name, old, new):
    ps, L, root = written(tmp_path)
    sub_number(ps.doc / "UE_ANSWERS.csv", "да", "нет") if "пересчётом" in name else None
    L["cp"]["S.UE.eval"]["outputs_sha256"] = {n: hashlib.sha256((ps.doc / n).read_bytes()).hexdigest() for n in CSV}
    before = snap(root)
    bad = mutant("due_eval", [(old, new)], tag=name).check(ps, L)
    if "пересчётом" in name:
        assert bad == []                                                                              # мутант пропустил согласованную подмену → test_check_catches_consistent_substitution ловит
        assert EV.check(ps, L) != []
    else:
        assert bad and snap(root) != before                                                           # мутант писал — внутренний снимок и мой снимок краснеют
        (ps.doc / "UE_STRAY.csv").unlink(missing_ok=True)


WRITE_MUT = [("запись до отказа (новые файлы пишутся, затем отказ)", "        raise SystemExit(\"файл уже есть с иным содержимым: %s (или нет каталога) — запись отказана до записи\" % \", \".join(stale))",
              "        [_put(d / n, s) for n, s in tx.items() if not (d / n).exists()]\n        raise SystemExit(\"файл уже есть с иным содержимым: %s\" % \", \".join(stale))"),
             ("перезапись иным содержимым разрешена", "    if stale or not d.is_dir():", "    if not d.is_dir():")]


def test_write_mutant_without_key_requirement_caught(tmp_path):
    """Таблицы с p без ключа S.UE.eval (№ 123): мутант без `_key_bad` не отказывает (падает позже иным исключением или пишет) — тест «без ключа» его ловит."""
    ps, L, root = fixed(tmp_path)
    del L["cp"]["S.UE.eval"]
    mt = mutant("due_eval", [("    _key_bad(ps, L)\n    fr, tp =", "    fr, tp =")], tag="nokey")
    before = snap(root)
    with pytest.raises((AssertionError, KeyError)):                                                   # KeyError — мутант дошёл до чтения несуществующего ключа, а не отказал
        assert refuses(lambda: mt.write(ps, L)) and snap(root) == before


@pytest.mark.parametrize("name,old,new", WRITE_MUT, ids=[m[0] for m in WRITE_MUT])
def test_write_mutants_caught(tmp_path, name, old, new):
    ps, L, root = fixed(tmp_path)
    (ps.doc / "UE_BOUND.csv").write_text("# чужое\n", encoding="utf-8")
    before = snap(root)
    assert refuses(lambda: EV.write(ps, L)) and snap(root) == before                                  # настоящий код
    mt = mutant("due_eval", [(old, new)], tag=name)
    with pytest.raises(AssertionError):
        assert refuses(lambda: mt.write(ps, L)) and snap(root) == before

