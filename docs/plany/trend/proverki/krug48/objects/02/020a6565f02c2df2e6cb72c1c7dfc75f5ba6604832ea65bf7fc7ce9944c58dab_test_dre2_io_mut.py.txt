"""E5T / лист E2, мутанты `dre2_io` (копии модуля в DRE2_MUT_DIR): проверка обязана проходить на боевом модуле и падать на копии."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dre2_helpers import assert_caught, guard, refuses  # noqa: F401


def c_write_once(IO):
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "a.json"
        assert IO.write_once(f, {"x": 1}) == "written" and IO.write_once(f, {"x": 1}) == "noop"
        h = IO.sha_file(f)
        refuses(IO.Refusal, IO.write_once, f, {"x": 2})
        assert IO.sha_file(f) == h
        assert [p.name for p in Path(td).iterdir()] == ["a.json"], "утёк временный файл"


def c_append_line(IO):
    with tempfile.TemporaryDirectory() as td:
        g = Path(td) / "j.jsonl"
        IO.append_line(g, {"d": "1", "v": 1}, unique_key="d")
        refuses(IO.Refusal, IO.append_line, g, {"d": "1", "v": 2}, unique_key="d")
        assert len(g.read_bytes().splitlines()) == 1
        refuses(IO.Refusal, IO.append_line, g, {"d": "3"}, prefix_sha="0" * 64)
        assert len(g.read_bytes().splitlines()) == 1


def c_append_rows_key(IO):
    with tempfile.TemporaryDirectory() as td:
        q = Path(td) / "t.parquet"
        IO.append_rows(q, pd.DataFrame({"k": [1, 2], "x": [1.0, 2.0]}), key="k")
        refuses(IO.Refusal, IO.append_rows, q, pd.DataFrame({"k": [2], "x": [9.0]}), key="k")
        assert list(pd.read_parquet(q)["x"]) == [1.0, 2.0]


def c_append_rows_schema(IO):
    with tempfile.TemporaryDirectory() as td:
        q = Path(td) / "t.parquet"
        IO.append_rows(q, pd.DataFrame({"k": [1], "x": [1.0]}), key="k")
        refuses(IO.Refusal, IO.append_rows, q, pd.DataFrame({"k": [4], "y": [6.0]}), key="k")
        assert list(pd.read_parquet(q).columns) == ["k", "x"]


def c_noop_nan(IO):
    with tempfile.TemporaryDirectory() as td:
        q = Path(td) / "t.parquet"
        a = pd.DataFrame({"k": [1, 2], "x": [1.0, np.nan]})
        IO.append_rows(q, a, key="k")
        assert IO.append_rows(q, a, key="k") == "noop", "NaN побитно равен NaN"


def c_signed_zero(IO):
    assert not IO.frames_equal(pd.DataFrame({"x": [0.0]}), pd.DataFrame({"x": [-0.0]}))


def c_snapshot_hidden(IO):
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        s0 = IO.snapshot([d])
        (d / ".leak.tmp").write_text("x")
        assert IO.diff_snapshots(s0, IO.snapshot([d])), "скрытый tmp-файл не виден снимку"


CASES = [
    ("write_once_overwrite", c_write_once, [('raise Refusal(f"write_once: файл есть, содержимое иное, перезапись запрещена: {rel(path)}")', '_put_atomic(path, data, replace=True); return "written"')]),
    ("write_once_tmp_leak", c_write_once, [("        if t.exists():\n            t.unlink()\n\n\ndef write_once", "        pass\n\n\ndef write_once")]),
    ("append_line_no_prefix", c_append_line, [("if prefix_sha is not None and sha_bytes(old) != prefix_sha:", "if False:")]),
    ("append_line_no_key_conflict", c_append_line, [("raise Refusal(f\"append_line: {unique_key}={row.get(unique_key)!r} уже записан иным содержимым\")", "pass")]),
    ("append_rows_no_key_check", c_append_rows_key, [('raise Refusal(f"append_rows: ключ {dict(zip(keys, r))} уже записан иным содержимым")', "pass")]),
    ("append_rows_no_schema_check", c_append_rows_schema, [("if list(old.columns) != list(df.columns) or list(old.dtypes) != list(df.dtypes):", "if False:")]),
    ("frames_nan_unequal", c_noop_nan, [("return x.tobytes() == y.tobytes()", "return bool(np.array_equal(x, y))")]),
    ("frames_signed_zero_equal", c_signed_zero, [("return x.tobytes() == y.tobytes()", "return bool(np.array_equal(x, y, equal_nan=True))")]),
    ("snapshot_skips_hidden", c_snapshot_hidden, [("if q.is_file():", 'if q.is_file() and not q.name.startswith("."):')]),
]


@pytest.mark.parametrize("tag,check,edits", CASES, ids=[c[0] for c in CASES])
def test_io_mutant_is_caught(tag, check, edits):
    assert_caught(check, "dre2_io", edits, tag)
