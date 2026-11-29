"""DEF7 п. 1: `fix_h --check 5` с нечитаемым рядом канала гибрида отказывает сообщением (rc 1), а не трассировкой ArrowInvalid."""
from test_gl3v_fix_h import HYB, _frozen, run


def test_unreadable_hybrid_series_is_red_message_not_traceback(tmp_path):
    t, _ = _frozen(tmp_path)
    (t / HYB).write_bytes(b"not a parquet file")  # sha расходится, чтение невозможно
    rc, out = run(t, "--check", "5")
    assert rc == 1, out
    assert "Traceback" not in out and "ArrowInvalid" not in out.split("не читается")[0], out
    assert "гибрид T4C7H5.ANC: ряд" in out and "не читается" in out, out


def test_unreadable_version_series_is_red_message_too(tmp_path):
    t, fz = _frozen(tmp_path)
    f = next(iter(fz["versions"][0]["series"]))
    (t / f).write_bytes(b"\x00broken")
    rc, out = run(t, "--check", "5")
    assert rc == 1 and "Traceback" not in out and "изменён или отсутствует" in out, out


def test_readable_substituted_series_still_red_without_unreadable_note(tmp_path):
    import pandas as pd
    t, _ = _frozen(tmp_path)
    d = pd.read_parquet(t / HYB)
    d["f"] = d["f"] * 1.01
    d.to_parquet(t / HYB, index=False)
    rc, out = run(t, "--check", "5")
    assert rc == 1 and "не читается" not in out and "гибрид T4C7H5.ANC: ряд" in out
