"""E5T / лист E4b, мутанты `dre2_run` (копии модуля в DRE2_MUT_DIR): замок до чтения цен (№ 30), заморозка и модуль вне неё (№ 171/172), запись только после шага 15 (№ 174), `--check` читает (№ 204 г), R-ARX."""
import contextlib
import copy
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dre2_fakes import CUT, DA, NOW, RUN, T_EXP, VY, base, ext, fake_top_stage, fresh, make_deps, make_tree, paths_of
from dre2_helpers import IO, assert_caught, guard, refuses  # noqa: F401
from test_dre2_run_issue import make_o


@contextlib.contextmanager
def top_patched(m):
    old = m.top_stage
    m.top_stage = fake_top_stage
    try:
        yield
    finally:
        m.top_stage = old


def tree_for(m, tmp, **kw):
    make_tree(tmp, **kw)
    return paths_of(tmp, m)


def c_open_existing(m, tmp):
    p = tree_for(m, tmp)
    m.open_lock(DA, p, now=NOW)
    refuses(IO.Refusal, m.open_lock, DA, p, NOW)


def c_open_da(m, tmp):
    p = tree_for(m, tmp)
    refuses(IO.Refusal, m.open_lock, "", p)
    assert not p.lock.exists()


def c_open_no_freeze(m, tmp):
    p = tree_for(m, tmp)
    q = m.RunPaths(freeze=tmp / "нет.json", lock=p.lock, vypusk=p.vypusk, runlog=p.runlog, nodes=p.nodes, code_root=p.code_root)
    refuses(IO.Refusal, m.open_lock, DA, q)


def c_open_module_outside(m, tmp):
    refuses(IO.Refusal, m.open_lock, DA, tree_for(m, tmp, add_module="c.py"))


def c_open_otkrytie(m, tmp):
    refuses(IO.Refusal, m.open_lock, DA, tree_for(m, tmp, files=lambda f: {k: v for k, v in f.items() if "otkrytie_raschet" not in k}))


def c_open_sha(m, tmp):
    p = tree_for(m, tmp)
    (p.code_root / "models_v2/s19/a.py").write_text("# изменён\n", encoding="utf-8")
    refuses(IO.Refusal, m.open_lock, DA, p)


def c_open_packages(m, tmp):
    p = tree_for(m, tmp)
    fr = json.loads(p.freeze.read_text())
    fr["packages"]["numpy"] = "0.0.1"
    p.freeze.write_text(json.dumps(fr))
    refuses(IO.Refusal, m.open_lock, DA, p)


def c_open_no_packages(m, tmp):
    refuses(IO.Refusal, m.open_lock, DA, tree_for(m, tmp, packages=False))


def c_open_code_record(m, tmp):
    p = tree_for(m, tmp)
    fr = json.loads(p.freeze.read_text())
    fr["sha_code"] = "0" * 64
    p.freeze.write_text(json.dumps(fr))
    refuses(IO.Refusal, m.open_lock, DA, p)


def c_gates_no_lock(m, tmp):
    refuses(IO.Refusal, m.gates, tree_for(m, tmp))


def c_gates_lock_other_freeze(m, tmp):
    p = tree_for(m, tmp)
    m.open_lock(DA, p, now=NOW)
    fr = json.loads(p.freeze.read_text())
    fr["note"] = "правка после замка"
    p.freeze.write_text(json.dumps(fr, sort_keys=True))
    refuses(IO.Refusal, m.gates, p)


def c_lock_before_read(m, tmp):
    calls, real = [], pd.read_parquet
    pd.read_parquet = lambda *a, **k: (calls.append(a), real(*a, **k))[1]
    try:
        p = tree_for(m, tmp)
        with contextlib.suppress(Exception):
            m.open_lock(DA, p, now=NOW)
    finally:
        pd.read_parquet = real
    assert calls == [], "до замка r3 прочитаны данные (№ 30)"


def c_issue_no_lock(m, tmp):
    calls = []
    deps, _ = make_deps(calls=calls)
    deps.Src2 = lambda: calls.append("Src2")
    p = tree_for(m, tmp)           # заморозка и строка check-arx есть, замка r3 нет: отказ обязан дать именно замок (до чтения цен)
    VY.append_runlog({"v": VY.RUNLOG_VERSION, "mode": "check-arx", "d": "2026-11-10", "start": None, "end": "x", "seconds": {}, "sha_code": m.load_freeze(p)[0], "status": "ok", "kinds": {}}, p.runlog)
    refuses(IO.Refusal, m.issue, "2026-11-10", paths=p, deps=deps, now=NOW)
    assert calls == [] and not p.vypusk.exists()


def c_arx_of(m, tmp):
    p = tree_for(m, tmp)
    m.open_lock(DA, p, now=NOW)
    refuses(IO.Refusal, m.issue, "2026-11-10", paths=p, deps=make_deps()[0], now=NOW)


def _distorted_deps():
    d, _ = make_deps()
    orig = d.rck_at

    def f(*a, **k):
        r, c = orig(*a, **k)
        r = r.copy()
        r.loc[5, "F"] = r.loc[5, "F"] * 1.000000001
        return r, c
    d.rck_at = f
    return d


def c_write_after_checks(m, tmp):
    p = fresh(tmp, m)
    with top_patched(m):
        refuses(IO.Refusal, m.issue, "2026-11-10", paths=p, deps=_distorted_deps(), now=NOW)
    assert not p.nodes.exists(), "nodes записаны до проверок шага 15 (№ 174)"


def c_checks_saved_rows(m, tmp):
    o = make_o()
    o["rck"] = o["rck"].copy()
    o["rck"].loc[7, "F"] *= 1.0000001
    refuses(IO.Refusal, m.checks, CUT, o)


def c_refusal_row(m, tmp):
    p = fresh(tmp, m)
    with top_patched(m):
        refuses(RuntimeError, m.issue, "2026-11-10", paths=p, deps=make_deps("w5")[0], now=NOW)
    assert [r["status"] for r in VY.read_rows(p.vypusk)] == ["нет выпуска"]


def c_check_reads(m, tmp):
    p = fresh(tmp, m)
    with top_patched(m):
        deps, _ = make_deps()
        m.issue("2026-11-10", paths=p, deps=deps, now=NOW)
        before = IO.snapshot([p.code_root])
        bad = m.check("2026-11-10", p, deps, watch=[p.code_root])
    assert bad == [] and IO.snapshot([p.code_root]) == before, "--check изменил файлы (№ 204 г): %s" % IO.diff_snapshots(before, IO.snapshot([p.code_root]))


def c_force_retro(m, tmp):
    p = fresh(tmp, m)
    with top_patched(m):
        assert m.issue("2026-11-10", paths=p, deps=make_deps()[0], now=NOW, force_retro=True)["status"] == "retro"


def c_nodes_hash_d(m, tmp):
    p = fresh(tmp, m)
    with top_patched(m):
        deps, _ = make_deps()
        m.issue("2026-11-10", paths=p, deps=deps, now=NOW)
        m.issue("2026-11-10", paths=p, deps=deps, now=NOW)      # повтор: sha_inputs не должен зависеть от записи строки d в nodes (№ 178)
    assert len(VY.read_rows(p.vypusk)) == 1


def _old():
    return pd.DataFrame({"a": np.arange(2198, dtype=float) + 1.0})


def c_tol_region(m, tmp):
    bad = _old()
    bad.loc[100, "a"] *= 1 + 1e-13
    refuses(IO.Refusal, m._same_rows, bad, _old(), "t")


def c_tol_value(m, tmp):
    bad = _old()
    bad.loc[2195, "a"] *= 1 + 1e-9
    refuses(IO.Refusal, m._same_rows, bad, _old(), "t")


def c_tol_zero(m, tmp):
    ok = _old()
    ok.loc[2195, "a"] *= 1 + 1e-13
    assert m._same_rows(ok, _old(), "t") == "tol"


def c_checks_pair(m, tmp):
    o = make_o()
    o["w9"] = o["w9"].copy()
    o["w9"].loc[o["w9"].index[-1], "t_plus"] = pd.Timestamp("2026-11-12")
    refuses(IO.Refusal, m.checks, CUT, o)


def c_checks_f(m, tmp):
    o = make_o()
    o["drr"] = o["drr"].copy()
    o["drr"].loc[o["drr"].index[-1], "F"] = np.nan
    refuses(IO.Refusal, m.checks, CUT, o)


A = 'if not (np.isfinite(df["F"].iloc[-1]) and df["F"].iloc[-1] > 0):'
CASES = [
    ("lock_overwritable", c_open_existing, [('    if paths.lock.exists():\n        raise IO.Refusal("замок уже стоит — повторное открытие запрещено")', "    if False:\n        pass")]),
    ("da_not_required", c_open_da, [('if not re.match(r"^да\\b.*\\d{2}\\.\\d{2}\\.\\d{4}", da or ""):', "if False:")]),
    ("freeze_absence_ignored", c_open_no_freeze, [("if not paths.freeze.exists():", "if False:")]),
    ("module_outside_freeze_ok", c_open_module_outside, [("    if need - set(files):", "    if False:")]),
    ("otkrytie_not_in_closure", c_open_otkrytie, [('| {"scripts/fwd/otkrytie_raschet.py"}', "| set()")]),
    ("closure_sha_not_compared", c_open_sha, [('        if bad:\n            raise IO.Refusal("%s ≠ заморозке: %s" % (nm, bad[:5]))', "        if False:\n            pass")]),
    ("packages_not_compared", c_open_packages, [('    if diff:\n        raise IO.Refusal("версии пакетов', '    if False:\n        raise IO.Refusal("версии пакетов')]),
    ("no_packages_accepted", c_open_no_packages, [("    if not want:", "    if False:")]),
    ("recorded_code_sha_ignored", c_open_code_record, [('if fr.get("sha_code") not in (None, code):', "if False:")]),
    ("gates_lock_not_required", c_gates_no_lock, [("        if not paths.lock.exists():", "        if False:")]),
    ("gates_lock_content_ignored", c_gates_lock_other_freeze, [('if (lk.get("sha_code"), lk.get("freeze")) != (code, fsha):', "if False:")]),
    ("read_before_lock", c_lock_before_read, [('    now = now or VY.now_msk()\n    return IO.write_once(', '    pd.read_parquet(str(paths.freeze.parent / "price.parquet"))\n    now = now or VY.now_msk()\n    return IO.write_once(')]),
    ("issue_without_lock", c_issue_no_lock, [("        code, fsha = gates(paths)\n        arx = arx_of(paths, code)", "        code, fsha = load_freeze(paths)\n        arx = arx_of(paths, code)")]),
    ("issue_without_check_arx_row", c_arx_of, [("    if not rows:\n        raise IO.Refusal(\"нет строки check-arx", "    if False:\n        raise IO.Refusal(\"нет строки check-arx")]),
    ("write_before_checks", c_write_after_checks, [("        o = chain(cut, deps, T, paths)\n", '        o = chain(cut, deps, T, paths)\n        for nm, key in (("k23", "date"), ("cfg8", "d")):\n            IO.append_rows(paths.nodes / (nm + ".parquet"), getattr(o["nodes"], nm).tail(1).drop(columns=["rv"], errors="ignore"), key=key)\n')]),
    ("checks_skip_saved_rows", c_checks_saved_rows, [('kinds = {k: _same_rows(o[k], pd.read_parquet(H / (SAVED[k] + ".parquet")), k) for k in SAVED}\n    return "ok" if', 'kinds = {k: "exact" for k in SAVED}\n    return "ok" if')]),
    ("no_refusal_row_on_failure", c_refusal_row, [("        if write:\n            VY.write_record(VY.refusal_record(", "        if False:\n            VY.write_record(VY.refusal_record(")]),
    ("check_writes", c_check_reads, [("rec = issue(d, write=False, paths=paths, deps=deps)", "rec = issue(d, write=True, paths=paths, deps=deps)")]),
    ("force_retro_ignored", c_force_retro, [("freeze_ok=not force_retro", "freeze_ok=True")]),
    ("nodes_hash_includes_row_d", c_nodes_hash_d, [("df[pd.to_datetime(df[key]) < pd.Timestamp(d)]", "df[pd.to_datetime(df[key]) <= pd.Timestamp(d)]")]),
    ("tolerance_for_all_rows", c_tol_region, [('pd.Timestamp("2026-11-10"), 2192', 'pd.Timestamp("2026-11-10"), 0')]),
    ("tolerance_1e_6", c_tol_value, [("rtol=1e-12, atol=0, equal_nan=True)", "rtol=1e-6, atol=0, equal_nan=True)")]),
    ("tolerance_zero", c_tol_zero, [("rtol=1e-12, atol=0, equal_nan=True)", "rtol=0, atol=0, equal_nan=True)")]),
    ("pair_of_issue_row_unchecked", c_checks_pair, [('if len(df) != n or pd.Timestamp(df["d"].iloc[-1]) != pd.Timestamp(cut) or pd.Timestamp(df["t_plus"].iloc[-1]) != o["t_exp"]:', "if False:")]),
    ("nonfinite_f_issue_row", c_checks_f, [(A, "if False:")]),
]


@pytest.mark.parametrize("tag,check,edits", CASES, ids=[c[0] for c in CASES])
def test_run_mutant_is_caught(tag, check, edits, tmp_path):
    n = iter(range(9))

    def fresh_dir(m):
        d = tmp_path / ("r%d" % next(n))
        d.mkdir()
        check(m, d)
    assert_caught(fresh_dir, "dre2_run", edits, tag)
