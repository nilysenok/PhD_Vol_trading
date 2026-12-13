"""E5T / лист E2, `dre2_io` (К3): запись «только один раз», дозапись, снимок. Известные ответы; отказ — до любой записи (№ 49, 174, 204 г)."""
import json

import numpy as np
import pandas as pd

from dre2_helpers import IO, guard, refuses  # noqa: F401


def test_write_once_written_noop_refusal(tmp_path):
    f = tmp_path / "a/b.json"
    assert IO.write_once(f, {"x": 1}) == "written"
    assert IO.write_once(f, {"x": 1}) == "noop"
    h = IO.sha_file(f)
    refuses(IO.Refusal, IO.write_once, f, {"x": 2})
    assert IO.sha_file(f) == h and [p.name for p in (tmp_path / "a").iterdir()] == ["b.json"], "отказ оставил следы или изменил файл"


def test_write_once_bytes_and_str_same_sha_noop(tmp_path):
    f = tmp_path / "t.txt"
    assert IO.write_once(f, "абв\n") == "written" and IO.write_once(f, "абв\n".encode("utf-8")) == "noop"


def test_refusal_is_systemexit_not_swallowed():
    assert issubclass(IO.Refusal, SystemExit) and not issubclass(IO.Refusal, Exception)


def test_append_line_only_appends_and_prefix(tmp_path):
    g = tmp_path / "j.jsonl"
    assert IO.append_line(g, {"d": "1", "v": 1}, unique_key="d") == "appended"
    assert IO.append_line(g, {"d": "1", "v": 1}, unique_key="d") == "noop"
    refuses(IO.Refusal, IO.append_line, g, {"d": "1", "v": 2}, unique_key="d")
    assert IO.append_line(g, {"d": "2", "v": 1}, unique_key="d") == "appended"
    old = g.read_bytes()
    refuses(IO.Refusal, IO.append_line, g, {"d": "3"}, prefix_sha="0" * 64)
    assert g.read_bytes() == old, "отказ по prefix_sha изменил файл"
    assert IO.append_line(g, {"d": "3"}, prefix_sha=IO.sha_bytes(old)) == "appended"
    assert g.read_bytes().startswith(old) and len(g.read_bytes().splitlines()) == 3


def test_append_line_torn_or_unreadable_file_refused_untouched(tmp_path):
    g = tmp_path / "j.jsonl"
    IO.append_line(g, {"d": "1"})
    torn = g.read_bytes() + b'{"d": "9"'
    g.write_bytes(torn)
    refuses(IO.Refusal, IO.append_line, g, {"d": "3"})
    assert g.read_bytes() == torn
    g.write_bytes(b"not json\n")
    refuses(IO.Refusal, IO.append_line, g, {"d": "3"})
    assert g.read_bytes() == b"not json\n"


def test_append_line_sorted_keys_utf8(tmp_path):
    g = tmp_path / "j.jsonl"
    IO.append_line(g, {"b": "я", "a": 1})
    assert g.read_text(encoding="utf-8") == '{"a": 1, "b": "я"}\n'


def test_append_rows_prefix_key_schema(tmp_path):
    q = tmp_path / "t.parquet"
    a = pd.DataFrame({"k": [1, 2], "x": [1.0, np.nan]})
    assert IO.append_rows(q, a, key="k") == "written"
    assert IO.append_rows(q, a, key="k") == "noop", "тот же ключ тем же содержимым (в т. ч. NaN) — пропуск"
    assert IO.append_rows(q, pd.DataFrame({"k": [2, 3], "x": [np.nan, 5.0]}), key="k") == "appended"
    got = pd.read_parquet(q)
    assert list(got["k"]) == [1, 2, 3] and IO.frames_equal(got.iloc[:2], a)
    before = IO.sha_file(q)
    refuses(IO.Refusal, IO.append_rows, q, pd.DataFrame({"k": [3], "x": [6.0]}), key="k")       # ключ иным содержимым
    refuses(IO.Refusal, IO.append_rows, q, pd.DataFrame({"k": [4], "y": [6.0]}), key="k")       # иная схема
    refuses(IO.Refusal, IO.append_rows, q, pd.DataFrame({"k": [5, 5], "x": [6.0, 6.0]}), key="k")  # дубль внутри
    refuses(IO.Refusal, IO.append_rows, q, pd.DataFrame({"k": [7], "x": [1]}), key="k")        # иной dtype (int вместо float)
    assert IO.sha_file(q) == before, "отказ изменил файл"
    assert [p.name for p in tmp_path.iterdir()] == ["t.parquet"], "утёк временный файл"


def test_frames_equal_bitwise_nan_and_signed_zero():
    a = pd.DataFrame({"x": [0.0, np.nan]})
    assert IO.frames_equal(a, pd.DataFrame({"x": [0.0, np.nan]}))
    assert not IO.frames_equal(a, pd.DataFrame({"x": [-0.0, np.nan]})), "−0.0 ≠ +0.0 побитно"
    assert not IO.frames_equal(a, pd.DataFrame({"x": [0.0, 1.0]}))
    assert not IO.frames_equal(a, pd.DataFrame({"y": [0.0, np.nan]}))
    assert not IO.frames_equal(a, a.astype("float32"))


def test_snapshot_sees_hidden_tmp_added_removed_changed(tmp_path):
    (tmp_path / "a.txt").write_text("1")
    s0 = IO.snapshot([tmp_path])
    (tmp_path / ".hidden.tmp").write_text("x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub/n.txt").write_text("n")
    d = IO.diff_snapshots(s0, IO.snapshot([tmp_path]))
    assert sorted(d) == sorted(["добавлен " + IO.rel(tmp_path / ".hidden.tmp"), "добавлен " + IO.rel(tmp_path / "sub/n.txt")])
    s1 = IO.snapshot([tmp_path])
    (tmp_path / "a.txt").write_text("2")
    (tmp_path / "sub/n.txt").unlink()
    assert sorted(IO.diff_snapshots(s1, IO.snapshot([tmp_path]))) == sorted(["изменён " + IO.rel(tmp_path / "a.txt"), "удалён " + IO.rel(tmp_path / "sub/n.txt")])
    assert IO.snapshot([tmp_path / "нет"]) == {} and IO.diff_snapshots(s1, s1) == []


def test_to_bytes_deterministic_json():
    assert IO.to_bytes({"b": 1, "a": [1, 2]}) == IO.to_bytes(json.loads('{"a": [1, 2], "b": 1}'))
