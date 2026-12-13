"""E5T / лист E4b, `dre2_run`: `--open`, заморозка, замок r3 (№ 30, 171, 172): отказы до записи; замок до первого чтения цен; выпуск без замка отказан до цепочки."""
import copy
import hashlib
import json

import pandas as pd
import pytest

from dre2_fakes import DA, NOW, RUN, fresh, make_deps, make_tree, paths_of
from dre2_helpers import IO, guard, refuses  # noqa: F401


def tree(tmp_path, name="a", **kw):
    return make_tree(tmp_path / name, **kw)


def test_open_lock_refusals_write_nothing(tmp_path):
    p, fr = tree(tmp_path)
    q = RUN.RunPaths(freeze=tmp_path / "a/нет.json", lock=p.lock, vypusk=p.vypusk, runlog=p.runlog, nodes=p.nodes, code_root=p.code_root)
    refuses(IO.Refusal, RUN.open_lock, DA, q)                                          # нет FREEZE_r3.json
    for da in ("", "да", "нет 20.11.2026", None):
        refuses(IO.Refusal, RUN.open_lock, da, p)                                      # нет «да» с датой
    assert not p.lock.exists() and not p.lock.parent.exists()


def test_open_lock_foreign_sha_module_outside_otkrytie_outside_packages(tmp_path):
    p, _ = tree(tmp_path, "a")
    (p.code_root / "models_v2/s19/a.py").write_text("# изменён после заморозки\n", encoding="utf-8")
    refuses(IO.Refusal, RUN.open_lock, DA, p)
    p2, _ = tree(tmp_path, "b", add_module="c.py")                                     # модуль s19 вне заморозки (№ 171/172)
    refuses(IO.Refusal, RUN.open_lock, DA, p2)
    p3, _ = tree(tmp_path, "c", files=lambda f: {k: v for k, v in f.items() if "otkrytie_raschet" not in k})   # грузится по пути, AST его не видит (№ 171)
    refuses(IO.Refusal, RUN.open_lock, DA, p3)
    p4, fr4 = tree(tmp_path, "d")
    fr4["packages"]["numpy"] = "0.0.1"
    p4.freeze.write_text(json.dumps(fr4), encoding="utf-8")
    refuses(IO.Refusal, RUN.open_lock, DA, p4)
    p5, _ = tree(tmp_path, "e", packages=False)
    refuses(IO.Refusal, RUN.open_lock, DA, p5)
    p6, fr6 = tree(tmp_path, "f")
    fr6["sha_code"] = "0" * 64                                                         # записанный sha замыкания ≠ вычисленному
    p6.freeze.write_text(json.dumps(fr6), encoding="utf-8")
    refuses(IO.Refusal, RUN.open_lock, DA, p6)
    for q in (p, p2, p3, p4, p5, p6):
        assert not q.lock.exists()


def test_open_lock_success_content_and_second_open_refused_same_now(tmp_path):
    p, _ = tree(tmp_path)
    assert RUN.open_lock(DA, p, now=NOW) == "written" and p.lock.exists()
    lk = json.loads(p.lock.read_text())
    code, fsha = RUN.load_freeze(p)
    assert lk["sha_code"] == code and lk["freeze"] == fsha and lk["da"] == DA and lk["v"] == "dre2-lock-1"
    before = p.lock.read_bytes()
    refuses(IO.Refusal, RUN.open_lock, DA, p, NOW)                                       # тот же now: write_once дал бы no-op — замок обязан отказать сам
    assert p.lock.read_bytes() == before and RUN.gates(p) == (code, fsha)


def test_closure_sha_known_answer():
    files = {"b.py": "22", "a.py": "11"}
    assert RUN.closure_sha(files) == hashlib.sha256(b"11  a.py\n22  b.py\n").hexdigest()


def test_gates_refuse_when_freeze_changed_after_lock_or_lock_from_other_freeze(tmp_path):
    p, fr = tree(tmp_path)
    RUN.open_lock(DA, p, now=NOW)
    fr["note"] = "правка после замка"                                                    # FREEZE перезаписан после замка
    p.freeze.write_text(json.dumps(fr, sort_keys=True), encoding="utf-8")
    refuses(IO.Refusal, RUN.gates, p)
    q, _ = tree(tmp_path, "b")
    refuses(IO.Refusal, RUN.gates, q)                                                    # замка нет
    assert RUN.gates(q, need_lock=False)[0] == RUN.load_freeze(q)[0]


def test_open_lock_reads_no_prices_before_lock_no30(tmp_path, monkeypatch):
    calls = []
    real = pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: (calls.append(a), real(*a, **k))[1])
    p, _ = tree(tmp_path)
    RUN.open_lock(DA, p, now=NOW)
    assert calls == [], "замок ставится до первого чтения цен: open_lock читал parquet"


def test_issue_without_lock_or_freeze_or_module_outside_refused_before_chain(tmp_path, monkeypatch):
    calls = []
    deps, _ = make_deps(calls=calls)
    deps.Src2 = lambda: calls.append("Src2")
    p, _ = tree(tmp_path)                                                                # замок не поставлен
    refuses(IO.Refusal, RUN.issue, "2026-11-10", paths=p, deps=deps, now=NOW)
    assert calls == [] and not p.vypusk.exists() and not p.nodes.exists() and not p.lock.exists()
    q = fresh(tmp_path / "b")
    (q.code_root / "models_v2/s19/extra.py").write_text("# новый модуль вне заморозки\n", encoding="utf-8")    # № 172: модуль вне заморозки → отказ выпуска
    refuses(IO.Refusal, RUN.issue, "2026-11-10", paths=q, deps=deps, now=NOW)
    assert calls == [] and not q.vypusk.exists()


def test_issue_without_check_arx_row_or_other_code_refused(tmp_path):
    p, _ = tree(tmp_path)
    RUN.open_lock(DA, p, now=NOW)
    calls = []
    deps, _ = make_deps(calls=calls)
    deps.Src2 = lambda: calls.append("Src2")
    refuses(IO.Refusal, RUN.issue, "2026-11-10", paths=p, deps=deps, now=NOW)         # нет строки check-arx
    for bad in ({"sha_code": "0" * 64}, {"status": "частично"}, {"mode": "issue"}):
        from dre2_helpers import IO as _IO  # noqa: F401
        row = {"v": "dre2-runlog-1", "mode": "check-arx", "d": "2026-11-10", "start": None, "end": "x", "seconds": {}, "sha_code": RUN.load_freeze(p)[0], "status": "ok", "kinds": {}, **bad}
        IO.append_line(p.runlog, row)
    refuses(IO.Refusal, RUN.issue, "2026-11-10", paths=p, deps=deps, now=NOW)
    assert calls == [] and not p.vypusk.exists()
