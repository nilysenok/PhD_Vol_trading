"""xgbtik: ключ кэша (подмена любого входа — промах), готовность ячейки, порядок задач запуска, ступени; мутанты."""
from __future__ import annotations

import shutil

import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, run as R, store as S0

SPEC = {"stage": "T1", "cols": ["a", "b"]}
ARGS = dict(matrix_sha="m1", setka_sha="s1", code="c1", spec=SPEC, ticker="SBER", h=5, year=2017)


def keys_ok(s):
    base = s.cell_key(**ARGS)
    assert base == s.cell_key(**ARGS)
    for field, other in (("matrix_sha", "m2"), ("setka_sha", "s2"), ("code", "c2"), ("spec", {**SPEC, "cols": ["a"]}),
                         ("ticker", "LKOH"), ("h", 1), ("year", 2018)):
        assert s.cell_key(**{**ARGS, field: other}) != base, f"ключ не зависит от {field}"


def test_key_depends_on_every_input():
    keys_ok(S0)


@pytest.mark.parametrize("old,new", [('body = {"matrix": matrix_sha, ', "body = {"), ('"setka": setka_sha, ', ""),
                                     ('"code": code, ', ""), ('"spec": spec, ', "")])
def test_key_mutants_caught(tmp_path, old, new):
    pkg = H.mutant(tmp_path, "store.py", old, new)
    with pytest.raises(AssertionError):
        keys_ok(H.mod(pkg, "store"))


def lifecycle(s, tmp_path):
    rows = pd.DataFrame({"x": [1.0]})
    meta = {"stage": "T1", "ticker": "SBER", "h": 5, "year": 2017}
    assert not s.is_done("T1", "SBER", 5, 2017, "k1", tmp_path)
    s.save(rows, meta, "k1", tmp_path)
    assert s.is_done("T1", "SBER", 5, 2017, "k1", tmp_path)
    assert not s.is_done("T1", "SBER", 5, 2017, "k2", tmp_path)  # иной ключ при тех же файлах — промах
    s.paths("T1", "SBER", 5, 2017, tmp_path)[0].unlink()
    assert not s.is_done("T1", "SBER", 5, 2017, "k1", tmp_path)


def test_cell_files_lifecycle(tmp_path):
    lifecycle(S0, tmp_path)


def test_is_done_mutant_ignores_key_caught(tmp_path):
    pkg = H.mutant(tmp_path, "store.py", 'return json.loads(js.read_text()).get("key") == key', "return True")
    with pytest.raises(AssertionError):
        lifecycle(H.mod(pkg, "store"), tmp_path / "w")


def test_changed_matrix_file_misses_cache(tmp_path):
    """Подмена входа при том же пути: sha матрицы другой → ключ другой → готовая ячейка считается неготовой."""
    f = tmp_path / "m.parquet"
    pd.DataFrame({"a": [1.0, 2.0]}).to_parquet(f)
    k1 = S0.cell_key(S0.sha_file(f), "s", "c", SPEC, "SBER", 5, 2017)
    S0.save(pd.DataFrame({"x": [1.0]}), {"stage": "T1", "ticker": "SBER", "h": 5, "year": 2017}, k1, tmp_path / "c")
    assert S0.is_done("T1", "SBER", 5, 2017, k1, tmp_path / "c")
    pd.DataFrame({"a": [1.0, 2.5]}).to_parquet(f)
    k2 = S0.cell_key(S0.sha_file(f), "s", "c", SPEC, "SBER", 5, 2017)
    assert k2 != k1 and not S0.is_done("T1", "SBER", 5, 2017, k2, tmp_path / "c")


def test_code_sha_tracks_cell_code(tmp_path):
    dst = tmp_path / "pkg"
    shutil.copytree(H.PKG, dst, ignore=shutil.ignore_patterns("__pycache__"))
    a = S0.code_sha(dst)
    assert a == S0.code_sha(H.PKG)
    (dst / "cell.py").write_text((dst / "cell.py").read_text() + "\n# x\n")
    assert S0.code_sha(dst) != a


def test_tasks_order_and_counts():
    t = R.tasks(["T3a", "T0", "T1"], list(data.TICKERS), consts.HORIZONS, consts.ANCHORS)
    by = {s: [x for x in t if x[0] == s] for s in ("T3a", "T0", "T1")}
    assert (len(by["T1"]), len(by["T3a"]), len(by["T0"])) == (17 * 3 * 9, 17 * 3 * 9, 27)
    assert {x[1] for x in by["T0"]} == {"ALL"} and [x[0] for x in t][0] == "T3a"
    for s, lst in by.items():  # внутри ступени сначала якоря 2017–2021, затем 2022–2025
        ys = [x[3] for x in lst]
        assert max(ys[: len(ys) * 5 // 9]) == 2021 and min(ys[len(ys) * 5 // 9:]) == 2022


def test_stage_columns_counts_and_nesting():
    cols = data.feature_cols()
    own, x122, allc = (consts.stage_cols(s, cols) for s in ("T3a", "T3b", "T1"))
    assert (len(own), len(x122), len(allc)) == (23, 122, 234) and set(own) < set(x122) < set(allc)
    assert consts.stage_cols("T4-3", cols) == cols and consts.STAGES["T4-3"][2] == 3 and consts.STAGES["T0"][1]
