"""L0-T: реестр испытаний (reestr): только дополняется, регистрация до расчёта, дубли по (id, h), N программы."""
from __future__ import annotations

import threading
from pathlib import Path

import gl3v_helpers as H
import pytest

ARGS = dict(team="T1", cycle="C1", scope="dev", code_sha="abc", params_sha="def")


def _raises(exc, fn):
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"ожидалось {exc.__name__}")


def props(r, tmp):
    p = tmp / "REESTR.csv"
    prior = tmp / "N_PRIOR.csv"
    prior.write_text("round,n,in_n\nR1,10,yes\nR2,7,no\nR3,5,yes\n", encoding="utf-8")
    assert r.read(p) == [] and r.n_prior(prior) == 15, "N прежних = сумма n при in_n = yes"
    r.register("K0", **ARGS, path=p, h=1)
    r.register("K0", **ARGS, path=p, h=5)  # тот же id, другой h — другая пара
    r.register("K1", **ARGS, path=p, h=1)
    raw1 = p.read_bytes()
    rows = r.read(p)
    assert [(x["kind"], x["id"], x["h"]) for x in rows] == [("reg", "K0", "1"), ("reg", "K0", "5"), ("reg", "K1", "1")]
    assert raw1.decode().splitlines()[0] == ",".join(r.HEADER) and raw1.count(b"kind,id,team") == 1
    assert rows[0]["scope"] == "dev" and rows[0]["code_sha"] == "abc" and rows[0]["time"]
    # дубль пары — по полям id и h, а не по позиции (не последняя строка!)
    _raises(r.RegistryError, lambda: r.register("K0", **ARGS, path=p, h=1))
    _raises(r.RegistryError, lambda: r.register("K0", **ARGS, path=p, h="5"))
    assert len(r.read(p)) == 3 and p.read_bytes() == raw1, "отказ ничего не пишет"
    # отказы по входу
    for kw in ({"scope": "test"}, {"scope": "diss"}, {"id": ""}, {"code_sha": ""}, {"params_sha": ""}):
        a = {"id": "X", **ARGS, **kw}
        _raises(r.RegistryError, lambda a=a: r.register(path=p, h=1, **a))
    for h in (2, 0, "x", True, None, 22.5):
        _raises(r.RegistryError, lambda h=h: r.register("X", **ARGS, path=p, h=h))
    assert p.read_bytes() == raw1
    # результат — только к зарегистрированной паре, один раз; дописывается отдельной строкой
    _raises(r.RegistryError, lambda: r.record("NOPE", 0.5, path=p, h=1))
    _raises(r.RegistryError, lambda: r.record("K1", 0.5, path=p, h=5))
    assert p.read_bytes() == raw1, "результат без регистрации не пишет ничего (регистрация ДО расчёта)"
    r.record("K0", 0.123456789, path=p, h=1)
    _raises(r.RegistryError, lambda: r.record("K0", 0.2, path=p, h=1))
    r.record("K0", 0.9, path=p, h=5)
    rows = r.read(p)
    res = [x for x in rows if x["kind"] == "res"]
    assert [(x["id"], x["h"], x["qlike_dev"]) for x in res] == [("K0", "1", "0.123456789"), ("K0", "5", "0.9")]
    assert res[0]["code_sha"] == "abc" and res[0]["scope"] == "dev" and res[0]["team"] == "T1"
    # только дополняется: прежние байты — префикс нового содержимого
    assert p.read_bytes().startswith(raw1) and len(rows) == 5
    raw2 = p.read_bytes()
    r.register("K2", **ARGS, path=p, h=22)
    assert p.read_bytes().startswith(raw2) and p.read_bytes().count(b"kind,id,team") == 1
    # N программы = уникальные пары (id, h) с reg + прежние; res-строки и дубли не растят
    assert r.n_program(p, prior) == 4 + 15
    r.register("F1", **{**ARGS, "scope": "full"}, path=p, h=1)
    assert r.n_program(p, prior) == 5 + 15
    with open(p, "a", encoding="utf-8", newline="") as f:  # посторонняя строка не dev/full — в N не входит
        f.write("reg,Z,T9,C1,diss,1,s,s,2026-01-01T00:00:00,,\n")
    assert r.n_program(p, prior) == 5 + 15
    # шапка и пустой файл
    q = tmp / "empty.csv"
    q.write_text("", encoding="utf-8")
    r.register("A", **ARGS, path=q, h=1)
    assert q.read_text(encoding="utf-8").splitlines()[0] == ",".join(r.HEADER)


def test_reestr_real(tmp_path):
    props(H.real("reestr"), tmp_path)


MUTANTS = {
    "append_rewrites_file": [('with open(path, "a", newline="", encoding="utf-8") as f:', 'with open(path, "w", newline="", encoding="utf-8") as f:')],
    "dup_by_position_last_row_only": [('if any(r["kind"] == "reg" and r["id"] == id and r.get("h") == h for r in read(path)):',
                                       'if any(r["kind"] == "reg" and r["id"] == id and r.get("h") == h for r in read(path)[-1:]):')],
    "dup_by_id_only": [('if any(r["kind"] == "reg" and r["id"] == id and r.get("h") == h for r in read(path)):',
                        'if any(r["kind"] == "reg" and r["id"] == id for r in read(path)):')],
    "dup_check_removed": [('    if any(r["kind"] == "reg" and r["id"] == id and r.get("h") == h for r in read(path)):\n        raise RegistryError(f"пара ({id!r}, h={h}) уже зарегистрирована")\n', "")],
    "record_without_registration": [('    if not reg:\n        raise RegistryError(f"пара ({id!r}, h={h}) не зарегистрирована")\n    if any',
                                     '    if not reg:\n        register(id, "", "", "dev", "-", "-", path=path, h=h)\n        reg = [r for r in read(path) if r["kind"] == "reg" and r["id"] == id and r.get("h") == h]\n    if any')],
    "record_twice_allowed": [('    if any(r["kind"] == "res" and r["id"] == id and r.get("h") == h for r in rows):\n        raise RegistryError(f"результат для ({id!r}, h={h}) уже записан")\n', "")],
    "record_ignores_h": [('reg = [r for r in rows if r["kind"] == "reg" and r["id"] == id and r.get("h") == h]', 'reg = [r for r in rows if r["kind"] == "reg" and r["id"] == id]')],
    "scope_unchecked": [('    if scope not in COUNTED_SCOPES:\n        raise RegistryError(f"scope {scope!r}: допустимы {COUNTED_SCOPES}")\n', "")],
    "h_any_int": [('str(h) not in {str(x) for x in HORIZONS}', "not str(h).isdigit()")],
    "id_not_required": [('if not id or not code_sha or not params_sha:', 'if not code_sha or not params_sha:')],
    "n_prior_ignores_in_n": [('if r["in_n"] == "yes")', 'if r["in_n"] in ("yes", "no"))')],
    "n_program_counts_rows": [("return len(pairs) + n_prior(prior)", 'return sum(1 for r in read(path)) + n_prior(prior)')],
    "n_program_counts_ids": [('pairs = {(r["id"], r.get("h"))', 'pairs = {(r["id"], None)')],
    "n_program_all_scopes": [('and r["scope"] in COUNTED_SCOPES}', "}")],
    "header_every_time": [("new = not path.exists() or path.stat().st_size == 0", "new = True")],
    "record_overwrites_reg_fields": [('"code_sha": r0["code_sha"]', '"code_sha": ""')],
}


@pytest.mark.parametrize("tag", sorted(MUTANTS))
def test_reestr_mutant_caught(tag, tmp_path):
    mod = H.mutant("reestr", *MUTANTS[tag], tag=tag)
    with pytest.raises(Exception):
        props(mod, tmp_path)


def test_reestr_concurrent_distinct_rows_all_intact(tmp_path):
    """Параллельные регистрации разных пар: все строки целы, шапка одна (блокировка записи работает)."""
    r = H.real("reestr")
    p = tmp_path / "R.csv"
    errs = []

    def work(k):
        try:
            for j in range(10):
                r.register(f"id{k}_{j}", **ARGS, path=p, h=5)
        except Exception as e:  # noqa: BLE001
            errs.append(e)

    p.write_text(",".join(r.HEADER) + "\n", encoding="utf-8")  # файл с шапкой уже есть
    ts = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    rows = r.read(p)
    assert not errs and len(rows) == 40 and len({x["id"] for x in rows}) == 40
    assert p.read_bytes().count(b"kind,id,team") == 1


@pytest.mark.xfail(strict=True, reason="L0: `new` (файла нет?) вычисляется до flock — два первых писателя пустого реестра "
                                       "оба пишут шапку; вторая шапка читается как строка данных")
def test_reestr_first_writers_write_one_header(tmp_path):
    r = H.real("reestr")
    p = tmp_path / "R.csv"
    barrier = threading.Barrier(2, timeout=1.0)
    base = type(r.Path())

    class Meet(base):
        def exists(self):
            ok = super().exists()
            try:
                barrier.wait()  # оба писателя увидели «файла нет» до любой записи
            except threading.BrokenBarrierError:
                pass
            return ok

    r.Path = Meet
    try:
        ts = [threading.Thread(target=lambda k=k: r.register(f"id{k}", **ARGS, path=p, h=1)) for k in range(2)]
        [t.start() for t in ts]
        [t.join() for t in ts]
    finally:
        r.Path = Path
    assert p.read_bytes().count(b"kind,id,team") == 1 and len(r.read(p)) == 2


@pytest.mark.xfail(strict=True, reason="L0: проверка дубля (read) и дозапись (_append) не под одной блокировкой — "
                                       "две одновременные register одной пары обе проходят и пишут дубль reg")
def test_reestr_register_same_pair_race_writes_one_row(tmp_path):
    r = H.real("reestr")
    p = tmp_path / "R.csv"
    barrier = threading.Barrier(2, timeout=1.0)
    orig = r.read

    def read_then_meet(path=r.REESTR):
        rows = orig(path)
        try:
            barrier.wait()  # обе проверки дубля завершены до любой записи
        except threading.BrokenBarrierError:
            pass
        return rows

    r.read = read_then_meet
    out = []

    def go():
        try:
            r.register("K0", **ARGS, path=p, h=1)
            out.append("ok")
        except r.RegistryError:
            out.append("dup")

    try:
        ts = [threading.Thread(target=go) for _ in range(2)]
        [t.start() for t in ts]
        [t.join() for t in ts]
    finally:
        r.read = orig
    assert sorted(out) == ["dup", "ok"] and len([x for x in orig(p) if x["kind"] == "reg"]) == 1
