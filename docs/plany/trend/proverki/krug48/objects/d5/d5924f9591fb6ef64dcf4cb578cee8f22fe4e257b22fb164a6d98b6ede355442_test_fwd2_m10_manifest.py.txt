"""E1T, G4 и G8: манифест только дописывается (цепочка prev), `--check` только читает и ловит подмены. Сеть подменена, запись — в tmp."""
import json

import pandas as pd
import pytest

import fwd2_helpers as H
from fwd2_helpers import C, D1, D2, HM, X, net_guard  # noqa: F401


@pytest.fixture
def built(tmp_path):
    w = H.world([D1, D2])
    H.go(tmp_path, w, D1, D1, HM(D1, "19:10"))                   # день 1: сначала main
    H.go(tmp_path, w, D1, D2, HM(D2 + (D2 - D1), "00:30"))       # затем full дня 1 и оба вида дня 2
    out = tmp_path / "fwd2"
    assert H.fails(out) == []
    return out, w


def rows(out):
    return [json.loads(x) for x in (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]


def test_manifest_fields_and_append_only_prefix_preserved(tmp_path):
    w = H.world([D1, D2])
    H.go(tmp_path, w, D1, D1, HM(D1, "19:10"))
    out = tmp_path / "fwd2"
    first = (out / "manifest.jsonl").read_bytes()
    r0 = rows(out)
    assert len(r0) == 3 and all(set(r) == set(X.KEYS) for r in r0) and r0[0]["prev"] == X.EMPTY_SHA
    r = r0[0]
    p = X.day_path(out, r["secid"], pd.Timestamp(r["day"]).date(), r["kind"])
    assert r["sha256"] == X.sha_bytes(p.read_bytes()) and r["rows"] == 54 and r["first_begin"].endswith("10:00:00") and r["last_begin"].endswith("18:50:00")
    assert r["loaded_at"] == "2026-11-11T19:10:00" and r["pages"] == 1 and r["delay_min"] == 15 and len(r["loader_sha256"]) == 64
    H.go(tmp_path, w, D1, D2, HM(D2.replace(day=13), "00:30"))
    assert (out / "manifest.jsonl").read_bytes().startswith(first) and len(rows(out)) > 3           # прежние байты не тронуты
    assert [r["prev"] for r in rows(out)][1] == X.sha_bytes(first.splitlines(True)[0])


def test_check_is_ok_on_honest_data_and_chain_is_prefix_sha(built):
    out, _ = built
    raw = (out / "manifest.jsonl").read_bytes().splitlines(True)
    rs = rows(out)
    for i in range(1, len(rs)):
        assert rs[i]["prev"] == X.sha_bytes(b"".join(raw[:i]))


def _edit(out, i, **kw):
    rs, lines = rows(out), (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    rs[i].update(kw)
    lines[i] = json.dumps(rs[i], ensure_ascii=False, sort_keys=True)
    (out / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_edit_of_old_row_field_caught_only_by_chain(built):
    out, _ = built
    _edit(out, 0, pages=7)                                       # поле, которое ничем, кроме цепочки prev, не проверяется
    assert any("цепочка" in f[1] for f in H.fails(out))


def test_edit_of_first_row_sha_caught(built):
    out, _ = built
    _edit(out, 0, sha256="0" * 64)
    assert H.fails(out)


def test_delete_first_row_truncate_newline_and_swap_caught(built, tmp_path):
    out, _ = built
    raw = (out / "manifest.jsonl").read_bytes()
    lines = raw.splitlines(True)
    cases = {"delete_first": b"".join(lines[1:]), "no_newline": raw[:-1], "swap": b"".join([lines[1], lines[0]] + lines[2:]), "drop_last": b"".join(lines[:-1])}
    for name, data in cases.items():
        (out / "manifest.jsonl").write_bytes(data)
        assert H.fails(out), name                                # удаление последней строки: файл дня остаётся вне манифеста
    (out / "manifest.jsonl").write_bytes(raw)
    assert H.fails(out) == []


def test_loaded_at_before_due_caught_in_last_row(built):
    out, _ = built
    n = len(rows(out)) - 1
    _edit(out, n, loaded_at="2026-11-11T10:00:00")               # последняя строка: цепочка цела — ловит только проверка «запись не раньше срока»
    assert any("не раньше" in f[1] for f in H.fails(out))


def test_check_catches_substituted_extra_lost_tmp_and_duplicate(built):
    out, _ = built
    f = X.day_path(out, "AFLT", D1, "full")
    orig = f.read_bytes()
    df = pd.read_parquet(f)
    df.loc[0, "close"] += 1.0
    df.to_parquet(f, index=False)
    assert any("sha256" in x[1] for x in H.fails(out))           # подмена файла
    f.write_bytes(orig)
    (out / "AFLT" / "extra.parquet").write_bytes(b"x")
    (out / "AFLT" / ".AFLT_x_main.parquet.tmp").write_bytes(b"x")
    assert any("вне манифеста" in x[1] for x in H.fails(out))    # лишний файл и tmp
    (out / "AFLT" / "extra.parquet").unlink()
    (out / "AFLT" / ".AFLT_x_main.parquet.tmp").unlink()
    assert H.fails(out) == []
    f.unlink()
    assert any("файл есть" in x[1] for x in H.fails(out))        # потерянный файл
    f.write_bytes(orig)
    lines = (out / "manifest.jsonl").read_bytes().splitlines(True)
    (out / "manifest.jsonl").write_bytes(b"".join(lines + [lines[-1]]))
    assert H.fails(out)                                          # повторная строка той же пары


def test_check_never_writes_snapshot_with_mtime_and_missing_dir_not_created(built, tmp_path, capsys):
    out, _ = built
    s = H.snap(out)
    assert C.main(["--out", str(out)]) == 0 and H.snap(out) == s                         # включая .lock и mtime
    (out / "AFLT" / "extra.parquet").write_bytes(b"x")
    s = H.snap(out)
    assert C.main(["--out", str(out)]) == 1 and H.snap(out) == s                         # и на красной проверке
    gone = tmp_path / "net_takogo"
    assert C.main(["--out", str(gone)]) == 1 and not gone.exists()
    assert [r for r in C.check(gone, H.nofwd(tmp_path)) if r[2] == "FAIL"] and not gone.exists()


def _rechain(out, fix):
    """Подделка «с пересчётом цепочки»: fix(строка) правит поля, prev всех строк пересчитывается — ловить обязаны проверки содержимого, не цепочка."""
    rs, raw = rows(out), b""
    for r in rs:
        fix(r)
        r["prev"] = X.sha_bytes(raw) if raw else X.EMPTY_SHA
        raw += (json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    (out / "manifest.jsonl").write_bytes(raw)


def _swap_file(out, secid, kind, df):
    p = X.day_path(out, secid, D1, kind)
    df.to_parquet(p, index=False)
    _rechain(out, lambda r: r.update(sha256=X.sha_bytes(p.read_bytes())) if (r["secid"], r["day"], r["kind"]) == (secid, D1.isoformat(), kind) else None)


def test_pair_main_vs_full_inconsistency_caught_even_with_consistent_sha_and_chain(built):
    out, _ = built
    df = pd.read_parquet(X.day_path(out, "AFLT", D1, "main"))
    df.loc[3, "close"] += 0.5                                    # main иной, чем full[≤ 18:50]; sha и цепочка пересчитаны честно
    _swap_file(out, "AFLT", "main", df)
    assert any("main == full" in f[1] for f in H.fails(out))


def test_schema_and_row_count_caught_with_consistent_sha_and_chain(built):
    out, _ = built
    df = pd.read_parquet(X.day_path(out, "AFLT", D1, "full"))
    _swap_file(out, "AFLT", "full", df.astype({"volume": "float64"}))
    assert any("схема" in f[1] for f in H.fails(out))
    _swap_file(out, "AFLT", "full", df)
    assert H.fails(out) == []
    _rechain(out, lambda r: r.update(rows=r["rows"] + 1) if (r["secid"], r["day"], r["kind"]) == ("AFLT", D1.isoformat(), "full") else None)
    assert any("число баров" in f[1] for f in H.fails(out))


def test_diff_frames_reports_order_only_difference_and_identical_is_empty():
    a = H.day_bars(D1).iloc[:5].reset_index(drop=True)
    assert X.diff_frames(a, a.copy()) == []
    b = a.iloc[::-1].reset_index(drop=True)                      # те же бары в ином порядке — не «тождественны»
    assert X.diff_frames(a, b)
    assert X.diff_frames(a, a.astype({"volume": "float64"})) and X.diff_frames(a, a.iloc[:4])


def test_loader_check_flag_delegates_and_reads_only(built, tmp_path, monkeypatch):
    out, _ = built
    monkeypatch.setattr(X, "OUT", out)                           # `--check` загрузчика берёт X.OUT при вызове; боевой каталог не трогается
    s = H.snap(out)
    assert H.L.main(["--check"]) == 0 and H.snap(out) == s
    monkeypatch.setattr(X, "OUT", tmp_path / "net_takogo")
    assert H.L.main(["--check"]) == 1 and not (tmp_path / "net_takogo").exists()
