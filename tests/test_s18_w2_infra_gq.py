"""W2-INFRA-T: `w1_guard` и `w1_queue` с `--wave W2` (Ж-275): команды G…J принимаются только в W2, A…F — только в W1; охрана W1-результатов в снимке W2; волна guard — глобальное состояние
(`WAVE`), фикстура возвращает W1 (№ 43/52). Только копии в tmp_path. Модули под тестом — боевые; при `W1_MUT_DIR` — копии `w1_guard.py` / `w1_queue.py` оттуда, если они там есть."""
import hashlib
import importlib.util
import os
import sys
from pathlib import Path

import pytest


def _load(name: str):
    d = os.environ.get("W1_MUT_DIR")
    if d and (Path(d) / (name + ".py")).exists():
        spec = importlib.util.spec_from_file_location(name + "_w2t", Path(d) / (name + ".py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    return importlib.import_module("models_v2.s18." + name)


G, Q = _load("w1_guard"), _load("w1_queue")
VARS = ("OMP_NUM_THREADS", "TORCH_NUM_THREADS")


@pytest.fixture(autouse=True)
def _wave_isolation():
    assert G.WAVE[0] == "W1", "волна guard протекла из предыдущего теста (№ 43/52)"
    yield
    if not os.environ.get("W2T_NO_RESET"):
        G.WAVE[0] = "W1"


def scan(tmp_path, body: str, x: str) -> list:
    d = tmp_path / "models_v2/s18"
    d.mkdir(parents=True, exist_ok=True)
    for p in d.glob("*.py"):
        p.unlink()
    (d / ("w%s_mod.py" % x.lower())).write_text("import numpy as np\nfrom pathlib import Path\n" + body, encoding="utf-8")
    return G.team_scan(x, root=tmp_path)


# ---- guard: --team ----
@pytest.mark.parametrize("x", list("GHIJ"))
def test_guard_team_gj_accepted_only_with_wave_w2(x, capsys):
    rc = G.main(["--wave", "W2", "--team", x])                                                       # принята: скан идёт (rc 0/1 зависит от кода команды)
    out = capsys.readouterr().out
    assert rc in (0, 1) and out.startswith("team %s:" % x) and "∉" not in out
    G.WAVE[0] = "W1"
    assert G.main(["--team", x]) == 1 and "∉ A…F" in capsys.readouterr().out                       # без --wave: отказ по списку команд
    assert G.main(["--wave", "W1", "--team", x]) == 1 and "∉ A…F" in capsys.readouterr().out


@pytest.mark.parametrize("x", list("ABCDEF"))
def test_guard_team_af_refused_with_wave_w2(x, capsys):
    assert G.main(["--wave", "W2", "--team", x]) == 1 and "∉ G…J" in capsys.readouterr().out


def test_guard_unknown_wave_rc2(capsys):
    assert G.main(["--wave", "W15", "--team", "G"]) == 2


def test_guard_scan_w2_own_paths_foreign_teams_and_w1_paths(tmp_path):
    ok = 'def f(df):\n    df.to_parquet("data/regen/harj_struct/W2/G/x.parquet")\n    Path("/x/scratchpad/w2/g/t.txt").write_text("a")\n'
    assert scan(tmp_path, ok, "G") == []
    for body in ('def f(df):\n    df.to_parquet("data/regen/harj_struct/W2/H/x.parquet")\n',      # чужая команда W2
                 'def f(df):\n    df.to_parquet("data/regen/harj_struct/W1/A/x.parquet")\n',      # результаты W1 — только чтение
                 'def f(df):\n    df.to_parquet("data/regen/harj_struct/W1/G/x.parquet")\n',      # путь W1 с буквой G
                 "from models_v2.s18 import wh_core\n", "import models_v2.s18.wi_x\n", "def f(x):\n    return np.roll(x, 1)\n", 'P = "CHECKPOINT.json"\n'):
        assert scan(tmp_path, body, "G"), body


def test_guard_scan_w2_imports(tmp_path):
    assert scan(tmp_path, "from models_v2.s18 import wg_core\nfrom models_v2.s18 import w1_eval\nfrom models_v2.s18 import wa_core\n", "G") == []      # свои и общие W1-модули — можно
    assert scan(tmp_path, "from models_v2.s18 import wg_core\n", "H")                                                                            # чужой из G…J — нельзя


# ---- guard: снимок ----
@pytest.fixture
def guarded(tmp_path, monkeypatch):
    t = tmp_path
    for d in ("data/regen/harj_struct/R", "data/regen/harj_struct/W1/A", "docs/otchety/harj_struct/W1", "docs/otchety/harj_x1", "models_v2/s18"):
        (t / d).mkdir(parents=True)
    (t / "data/regen/harj_struct/R/rck.parquet").write_bytes(b"rck")
    (t / "data/regen/harj_struct/W1/A/a1.parquet").write_bytes(b"a1")
    (t / "docs/otchety/harj_struct/W1/W1_SUMMARY.csv").write_text("v\n")
    (t / "docs/otchety/harj_x1/CHECKPOINT.json").write_text("{}")
    (t / "docs/otchety/harj_x1/ALL_TRIALS.csv").write_text("id\n")
    for m in ("r_walk", "w1_eval", "wa_core", "wg_free"):
        (t / "models_v2/s18" / (m + ".py")).write_text("x = 1\n")
    monkeypatch.setattr(G, "ROOT", t)
    monkeypatch.setattr(G, "H", t / "data/regen")
    monkeypatch.setattr(G, "DIRS", [t / "data/regen/harj_struct/R"])
    monkeypatch.setattr(G, "FILES", [t / "docs/otchety/harj_x1/CHECKPOINT.json", t / "docs/otchety/harj_x1/ALL_TRIALS.csv"])
    monkeypatch.setattr(G, "W2_DIRS", [t / "data/regen/harj_struct/W1", t / "docs/otchety/harj_struct/W1"])
    return t


def test_snapshot_w2_guards_w1_results_and_modules_w1_does_not(guarded):
    s1 = set(G.snapshot())
    G.WAVE[0] = "W2"
    s2 = set(G.snapshot())
    w1_extra = {"data/regen/harj_struct/W1/A/a1.parquet", "docs/otchety/harj_struct/W1/W1_SUMMARY.csv", "models_v2/s18/w1_eval.py", "models_v2/s18/wa_core.py"}
    assert w1_extra.isdisjoint(s1) and w1_extra <= s2 and s1 <= s2
    assert "models_v2/s18/wg_free.py" not in s2                 # модули W2-команд не охраняются


@pytest.mark.parametrize("what", ["w1_result", "w1_summary", "w1_module", "wa_module", "new_w1_file"])
def test_compare_w2_catches_changes_in_w1_inputs(guarded, what):
    G.WAVE[0] = "W2"
    s = G.snapshot()
    {"w1_result": lambda: (guarded / "data/regen/harj_struct/W1/A/a1.parquet").write_bytes(b"zz"),
     "w1_summary": lambda: (guarded / "docs/otchety/harj_struct/W1/W1_SUMMARY.csv").write_text("v2\n"),
     "w1_module": lambda: (guarded / "models_v2/s18/w1_eval.py").write_text("x = 2\n"),
     "wa_module": lambda: (guarded / "models_v2/s18/wa_core.py").write_text("x = 2\n"),
     "new_w1_file": lambda: (guarded / "data/regen/harj_struct/W1/A/new.parquet").write_bytes(b"x")}[what]()
    assert G.compare(s, G.snapshot()) != []


def test_w1_change_not_a_violation_under_w1_wave(guarded):
    s = G.snapshot()
    (guarded / "data/regen/harj_struct/W1/A/a1.parquet").write_bytes(b"zz")
    assert G.compare(s, G.snapshot()) == []                     # в W1 эти файлы — рабочие


def test_guard_main_sets_wave_for_snapshot_and_returns_to_w1_on_next_run(guarded, tmp_path):
    f2, f1 = tmp_path / "s2.json", tmp_path / "s1.json"
    assert G.main(["--wave", "W2", "--snapshot", "--file", str(f2)]) == 0 and G.WAVE[0] == "W2"
    assert G.main(["--snapshot", "--file", str(f1)]) == 0 and G.WAVE[0] == "W1"                 # следующий запуск без --wave — снова W1
    import json
    s2, s1 = set(json.loads(f2.read_text())), set(json.loads(f1.read_text()))
    assert "data/regen/harj_struct/W1/A/a1.parquet" in s2 and "data/regen/harj_struct/W1/A/a1.parquet" not in s1
    (guarded / "data/regen/harj_struct/W1/A/a1.parquet").write_bytes(b"zz")
    assert G.main(["--wave", "W2", "--compare", "--file", str(f2)]) == 1                       # изменение W1-результата — нарушение в W2
    assert G.main(["--wave", "W1", "--compare", "--file", str(f1)]) == 0


def test_guard_main_w2_snapshot_file_default_is_separate_from_w1():
    assert G.W2_SNAP != G.SNAP and "w2" in str(G.W2_SNAP)


# ---- queue ----
@pytest.fixture
def q(tmp_path, monkeypatch):
    base = tmp_path / "W1"
    for a, v in (("BASE", base), ("LOG", base / "queue.log"), ("SLOTS", base / ".slots"), ("ROOT", tmp_path)):
        monkeypatch.setattr(Q, a, v)
    monkeypatch.setattr(Q, "refuse_reason", lambda path=None: "")
    (tmp_path / "cmd.py").write_text("import os, sys, pathlib\npathlib.Path(sys.argv[1]).write_text(os.environ['OMP_NUM_THREADS'])\n", encoding="utf-8")
    return dict(out=tmp_path / "out.txt", cmd=[sys.executable, str(tmp_path / "cmd.py"), str(tmp_path / "out.txt")])


@pytest.mark.parametrize("x", list("GHIJ"))
def test_queue_gj_accepted_only_with_wave_w2(q, x):
    assert Q.run(x, 1, 4, 0.0, q["cmd"]) == 3 and not q["out"].exists()                     # без --wave
    assert Q.run(x, 1, 4, 0.0, q["cmd"], "W1") == 3 and not q["out"].exists()
    assert Q.run(x, 2, 4, 0.0, q["cmd"], "W2") == 0 and q["out"].read_text() == "2"
    assert "\t%s\t" % x in Q.LOG.read_text(encoding="utf-8")                                 # в журнале — реальная команда


@pytest.mark.parametrize("x", ["G", "K", "", "Z"])
def test_queue_main_wave_flag_and_team_letters(q, x):
    base = ["run", "--team", x, "--threads", "1"]
    expect = 0 if x == "G" else 3
    assert Q.main(base + ["--wave", "W2", "--"] + q["cmd"]) == expect
    q["out"].unlink() if q["out"].exists() else None
    assert Q.main(base + ["--"] + q["cmd"]) == 3                                              # без --wave G…J не принимаются


def test_queue_wave_w2_refuses_unknown_wave_and_bounds(q):
    assert Q.run("G", 1, 4, 0.0, q["cmd"], "W3") == 3
    assert Q.run("G", 4, 4, 0.0, q["cmd"], "W2") == 3 and Q.run("G", 0, 4, 0.0, q["cmd"], "W2") == 3 and Q.run("G", 1, 4, 0.0, [], "W2") == 3
    assert not q["out"].exists()


@pytest.mark.xfail(strict=True, reason="ДЕФЕКТ w1_queue.run: при --wave W2 команды A…F тоже принимаются (отображение G…J -> A не отсекает A…F); W2_INFRA.md п. 3 обещает rc 3")
@pytest.mark.parametrize("x", list("ABCDEF"))
def test_queue_af_refused_with_wave_w2(q, x):
    assert Q.run(x, 1, 4, 0.0, q["cmd"], "W2") == 3 and not q["out"].exists()


def test_zz_canary_guard_wave_is_w1_at_the_end():
    assert G.WAVE[0] == "W1"
