"""FRZT: трасса прогона (`trace_child` под audit hook в дочернем процессе с подставным `dre2_run.main`), `run_trace`, реальный `--plan` (DRE2_SLOW=1)."""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from dre2_freeze_helpers import FZ, IO, ROOT, SCRATCH, strict  # noqa: F401
from dre2_helpers import DRE, SLOW, guard, refuses  # noqa: F401

CHILD = '''
import importlib.util, os, sys, types
from pathlib import Path
sys.path.insert(0, %r)
modpath, out, tmp = sys.argv[1:4]
spec = importlib.util.spec_from_file_location("frz_under_test", modpath)
M = importlib.util.module_from_spec(spec); sys.modules["frz_under_test"] = M; spec.loader.exec_module(M)
from models_v2.s19 import dre2_run as R
tmp = Path(tmp)
def fake(argv):
    assert argv[0] == "--check-arx"
    open(tmp / "r.txt").read()
    open(tmp / "w.txt", "w").write("x")
    open(tmp / "a.txt", "a").write("x")
    open(tmp / "rp.txt", "r+").read()
    for nm, fl in (("o.txt", os.O_WRONLY | os.O_CREAT), ("rw.txt", os.O_RDWR), ("t.txt", os.O_WRONLY | os.O_TRUNC)):
        os.close(os.open(tmp / nm, fl))
    s = importlib.util.spec_from_file_location("dyn", tmp / "dyn.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    g = types.ModuleType("ghost"); g.__file__ = str(tmp / "ghost.py"); sys.modules["ghost"] = g
    r = types.ModuleType("relmod"); r.__file__ = "torch/_ops.py"; sys.modules["relmod"] = r
    return int(os.environ.get("FAKE_RC", "0"))
R.main = fake
sys.exit(M.trace_child(out))
''' % str(ROOT)
_MEMO = {}


def child(M, rc=0):
    key = (M.__file__, rc)
    if key in _MEMO:
        return _MEMO[key]
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        for nm in ("r.txt", "w.txt", "a.txt", "rp.txt", "o.txt", "rw.txt", "t.txt", "dyn.py", "ghost.py"):
            (t / nm).write_text("x = 1\n" if nm.endswith(".py") else "x")
        (t / "child.py").write_text(CHILD, encoding="utf-8")
        r = subprocess.run([sys.executable, "-W", "ignore", str(t / "child.py"), M.__file__, str(t / "out.json"), str(t)], capture_output=True, text=True, env={**os.environ, "FAKE_RC": str(rc)})
        assert r.returncode == 0, r.stderr[-800:]
        tr = json.loads((t / "out.json").read_text(encoding="utf-8"))
        n = lambda names: {str(Path(os.path.realpath(t / x))) for x in names}
        tr = {"rc": tr["rc"], "read": {os.path.realpath(p) for p in tr["read"]}, "write": {os.path.realpath(p) for p in tr["write"]}, "t": str(Path(os.path.realpath(t)))}
    _MEMO[key] = tr
    return tr


@strict
def c_trace(M):
    tr = child(M)
    t = lambda x: os.path.join(tr["t"], x)
    assert tr["rc"] == 0
    assert {t("r.txt"), t("dyn.py"), t("ghost.py")} <= tr["read"], sorted(tr["read"])[:5]     # чтение; загрузка модуля по пути; модуль без открытия файла (из sys.modules)
    assert {t(x) for x in ("w.txt", "a.txt", "rp.txt", "o.txt", "rw.txt", "t.txt")} <= tr["write"], sorted(tr["write"])    # w, a, r+, O_WRONLY|O_CREAT, O_RDWR, O_TRUNC
    assert not tr["write"] & {t("r.txt"), t("dyn.py"), t("ghost.py")} and not tr["read"] & {t("w.txt"), t("a.txt"), t("rw.txt"), t("o.txt")}
    assert not [p for p in tr["read"] if not os.path.isabs(p)] and "torch/_ops.py" not in tr["read"]


def test_trace_child_classifies_read_write_and_modules():
    c_trace(FZ)


@strict
def c_rc(M):
    assert child(M, rc=3)["rc"] == 3            # rc прогона --check-arx доходит до трассы


def test_trace_child_records_rc_of_check_arx():
    c_rc(FZ)


def _fake_run(rc, payload):
    def run(args, **k):
        if payload is not None:
            Path(args[-1]).write_text(json.dumps(payload), encoding="utf-8")
        return subprocess.CompletedProcess(args, rc, "out", "err")
    return run


@strict
def c_run_trace(M):
    real = M.subprocess.run
    try:
        M.subprocess.run = _fake_run(0, {"rc": 0, "read": [], "write": []})
        tr = M.run_trace()
        assert tr["stdout"] == "out" and "seconds" in tr
        for rc, pl in ((1, {"rc": 0, "read": [], "write": []}), (0, None), (0, {"rc": 2, "read": [], "write": []})):
            M.subprocess.run = _fake_run(rc, pl)
            refuses(IO.Refusal, M.run_trace)
    finally:
        M.subprocess.run = real


def test_run_trace_refuses_failed_child_missing_file_or_fail_rc():
    c_run_trace(FZ)


@SLOW
def test_real_plan_reads_only_and_covers_reference_lists():
    ps = [DRE, ROOT / "data/dre_fwd", ROOT / "data/fwd2"]
    before, t0 = IO.snapshot(ps), time.time()
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s19.dre2_freeze", "--plan"], cwd=str(ROOT), env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True)
    (SCRATCH / "plan_real.txt").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr[-2000:], encoding="utf-8")
    assert r.returncode == 0 and "самопроверка: ok" in r.stdout, r.stderr[-1500:]
    assert IO.snapshot(ps) == before and not (DRE / "FREEZE_r3.json").exists()
    out = r.stdout.split("[files]")[1]
    files, arts = out.split("[artifacts]")
    paths = [l.split("  ", 1)[1] for l in files.splitlines() if "  " in l], [l.split("  ", 1)[1] for l in arts.splitlines() if "  " in l and "самопроверка" not in l]
    assert "models_v2/s19/dre2_freeze.py" in paths[0] and OTK_IN(paths[0])
    assert not [p for p in paths[0] + paths[1] if p.startswith(("data/fwd2/", "data/dre_fwd/")) or p.endswith("FREEZE_r3.json")]
    assert set(FZ.NEED_ART) <= set(paths[1]) and len(paths[0]) > 300           # 40 энкодеров, accepted, feat_registry, X2_DECISION
    print("plan seconds", round(time.time() - t0, 1), "files", len(paths[0]), "artifacts", len(paths[1]))


def OTK_IN(files):
    return FZ.OTK in files
