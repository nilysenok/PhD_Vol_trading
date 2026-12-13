"""W1-GUARD-T: изоляция волны (`w1_guard`): статический скан `--team X` и снимок/сравнение охраняемых файлов. Только копии в tmp_path; боевой снимок не строится.
Модуль под тестом — боевой; при `W1_MUT_DIR` — копия `w1_guard.py` оттуда (`test_s18_w1_guard_mut.py`)."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pytest


def _module():
    d = os.environ.get("W1_MUT_DIR")
    if not d:
        from models_v2.s18 import w1_guard
        return w1_guard
    spec = importlib.util.spec_from_file_location("w1_guard_under_test", Path(d) / "w1_guard.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


G = _module()
OWN = 'OUT = Path("data/regen/harj_struct/W1/A")\n'


def scan(tmp_path, body: str, x: str = "A") -> list:
    d = tmp_path / "models_v2/s18"
    d.mkdir(parents=True, exist_ok=True)
    for p in d.glob("*.py"):
        p.unlink()
    (d / ("w%s_mod.py" % x.lower())).write_text("import numpy as np\nimport pandas as pd\nfrom pathlib import Path\n" + body, encoding="utf-8")
    return G.team_scan(x, root=tmp_path)


BAD = {
    "to_parquet_foreign": 'def f(df):\n    df.to_parquet("data/regen/harj_struct/R/x.parquet")\n',
    "to_csv_foreign": 'def f(df):\n    df.to_csv("docs/otchety/x.csv")\n',
    "open_w_foreign": 'def f():\n    open("docs/x.md", "w").write("a")\n',
    "open_mode_kw": 'def f():\n    open("docs/x.md", mode="a")\n',
    "write_text_foreign": 'def f():\n    Path("data/regen/other/x").write_text("a")\n',
    "write_bytes_foreign": 'def f():\n    Path("data/regen/other/x").write_bytes(b"a")\n',
    "np_save": 'def f(a):\n    np.save("data/z.npy", a)\n',
    "shutil_copy": 'import shutil\ndef f():\n    shutil.copy("a", "data/regen/foo/b")\n',
    "other_team_dir": 'def f(df):\n    df.to_parquet("data/regen/harj_struct/W1/B/x.parquet")\n',
    "param_with_data_literal": 'def f(p):\n    (p / "data/x").write_text("a")\n',
    "foreign_via_var": "P = Path('data/regen/harj_struct/R')\ndef f(df):\n    df.to_parquet(P / 'x.parquet')\n",
    "open_positional_wb": "def f():\n    open('docs/x', 'wb')\n",
    "import_alias_pkg": "import models_v2.s18.wb_x as q\n",
    "import_other_team_from":"from models_v2.s18 import wb_core\n",
    "import_other_team_module": "import models_v2.s18.wc_x\n",
    "import_other_team_from_mod": "from models_v2.s18.wb_core import f\n",
    "np_roll": "def f(x):\n    return np.roll(x, 1)\n",
    "series_roll": "def f(x):\n    return x.roll(1)\n",
    "literal_checkpoint": 'P = "docs/otchety/harj_x1/CHECKPOINT.json"\n',
    "literal_all_trials": 'P = "ALL_TRIALS.csv"\n',
    "literal_status": 'P = "STATUS.md"\n',
    "literal_resheniya": 'P = "docs/resheniya/x.md"\n',
    "python_dash_c": 'CMD = "python3 -c print(1)"\n',
}
GOOD = {
    "own_dir_literal": 'def f(df):\n    df.to_parquet("data/regen/harj_struct/W1/A/x.parquet")\n',
    "own_var": OWN + "def f(df):\n    df.to_parquet(OUT / 'x.parquet')\n",
    "own_open": 'def f():\n    open("data/regen/harj_struct/W1/A/x.csv", "w").write("a")\n',
    "own_chain": OWN + "R = OUT / 'sub'\ndef f(df):\n    df.to_csv(R / 'x.csv')\n",
    "scratch": 'def f():\n    Path("/x/scratchpad/w1/a/t.txt").write_text("a")\n',
    "param_path": "def f(p, df):\n    df.to_parquet(p)\n",
    "read_only": 'def f():\n    open("data/x.csv")\n    return pd.read_parquet("data/regen/harj_struct/R/x.parquet")\n',
    "str_replace": 'X = "abc".replace("a", "b")\n',
    "own_import": "from models_v2.s18 import wa_core\n",
    "common_import": "from models_v2.s18 import r_walk\n",
}


@pytest.mark.parametrize("name", sorted(BAD))
def test_scan_catches(tmp_path, name):
    assert scan(tmp_path, BAD[name]), name


GAPS = {     # пропуски скана (Ж-274 п. 5: «запись только в свои пути», «нет np.roll»): должны ловиться; xfail strict — дефект воспроизведён
    "from_numpy_roll": "from numpy import roll\ndef f(x):\n    return roll(x, 1)\n",
    "path_open_w": "def f():\n    Path('data/regen/other/x').open('w')\n",
    "savetxt": "def f(a):\n    np.savetxt('data/x.txt', a)\n",
    "getattr_roll": "def f(x):\n    return getattr(np, 'roll')(x, 1)\n",
    "to_parquet_kw": "def f(df):\n    df.to_parquet(path='data/regen/harj_struct/R/x.parquet')\n",
    "importlib_other": "import importlib\ndef f():\n    importlib.import_module('models_v2.s18.wb_x')\n",
    "os_remove_foreign": "import os\ndef f():\n    os.remove('data/regen/harj_struct/R/rck.parquet')\n",
}


@pytest.mark.xfail(strict=True, reason="ДЕФЕКТ w1_guard.scan: нарушение не замечено (воспроизведение — этот тест); убрать xfail после исправления автора")
@pytest.mark.parametrize("name", sorted(GAPS))
def test_scan_gaps_probe(tmp_path, name):
    assert scan(tmp_path, GAPS[name]), name


@pytest.mark.parametrize("name", sorted(GOOD))
def test_scan_lets_legitimate_through(tmp_path, name):
    assert scan(tmp_path, GOOD[name]) == [], name


def test_scan_import_of_other_team_depends_on_x(tmp_path):
    assert scan(tmp_path, "from models_v2.s18 import wb_core\n", "B") == []
    assert scan(tmp_path, "from models_v2.s18 import wa_core\n", "B")
    assert scan(tmp_path, 'def f(df):\n    df.to_csv("data/regen/harj_struct/W1/B/x.csv")\n', "B") == []


def test_scan_all_violations_listed_with_location(tmp_path):
    out = scan(tmp_path, BAD["np_roll"] + BAD["literal_status"] + BAD["import_other_team_from"])
    assert len(out) == 3 and all("wa_mod.py:" in o for o in out)


def test_scan_empty_team_dir_and_bad_team(tmp_path, capsys):
    assert G.team_scan("A", root=tmp_path)
    assert G.main(["--team", "Q"]) == 1
    assert G.main([]) == 2


# ---- снимок / сравнение: на копии охраняемых файлов в tmp_path ----
@pytest.fixture
def guarded(tmp_path, monkeypatch):
    r, ck = tmp_path / "data/regen/harj_struct/R", tmp_path / "docs/otchety/harj_x1"
    (r).mkdir(parents=True)
    ck.mkdir(parents=True)
    (tmp_path / "models_v2/s18").mkdir(parents=True)
    (r / "rck.parquet").write_bytes(b"rck")
    (ck / "CHECKPOINT.json").write_text("{}")
    (ck / "ALL_TRIALS.csv").write_text("id\n")
    (tmp_path / "models_v2/s18/r_walk.py").write_text("x = 1\n")
    (tmp_path / "models_v2/s18/wa_free.py").write_text("x = 1\n")      # не охраняется
    monkeypatch.setattr(G, "ROOT", tmp_path)
    monkeypatch.setattr(G, "DIRS", [r])
    monkeypatch.setattr(G, "FILES", [ck / "CHECKPOINT.json", ck / "ALL_TRIALS.csv"])
    return tmp_path


def test_snapshot_content_and_unchanged_compare(guarded):
    s = G.snapshot()
    assert s["data/regen/harj_struct/R/rck.parquet"] == hashlib.sha256(b"rck").hexdigest()
    assert set(s) == {"data/regen/harj_struct/R/rck.parquet", "docs/otchety/harj_x1/CHECKPOINT.json", "docs/otchety/harj_x1/ALL_TRIALS.csv", "models_v2/s18/r_walk.py"}
    assert G.compare(s, G.snapshot()) == []


@pytest.mark.parametrize("what", ["modified", "deleted", "new_in_dir", "ckpt_modified", "module_modified", "new_guarded_module", "trials_modified"])
def test_compare_catches_change_on_copy(guarded, what):
    s = G.snapshot()
    R = guarded / "data/regen/harj_struct/R"
    {"modified": lambda: (R / "rck.parquet").write_bytes(b"rck2"), "deleted": lambda: (R / "rck.parquet").unlink(), "new_in_dir": lambda: (R / "new.parquet").write_bytes(b"x"),
     "ckpt_modified": lambda: (guarded / "docs/otchety/harj_x1/CHECKPOINT.json").write_text('{"a": 1}'), "module_modified": lambda: (guarded / "models_v2/s18/r_walk.py").write_text("x = 2\n"),
     "new_guarded_module": lambda: (guarded / "models_v2/s18/rr_new.py").write_text("x"), "trials_modified": lambda: (guarded / "docs/otchety/harj_x1/ALL_TRIALS.csv").write_text("id\nS\n")}[what]()
    assert G.compare(s, G.snapshot()) != []


def test_compare_ignores_own_team_files_and_ds_store(guarded):
    s = G.snapshot()
    (guarded / "models_v2/s18/wa_free.py").write_text("x = 5\n")
    (guarded / "data/regen/harj_struct/R/.DS_Store").write_bytes(b"x")
    assert G.compare(s, G.snapshot()) == []


def test_main_snapshot_compare_roundtrip_and_rc(guarded, tmp_path):
    f = tmp_path / "snap.json"
    assert G.main(["--snapshot", "--file", str(f)]) == 0 and json.loads(f.read_text())
    assert G.main(["--compare", "--file", str(f)]) == 0
    (guarded / "data/regen/harj_struct/R/rck.parquet").write_bytes(b"zzz")
    assert G.main(["--compare", "--file", str(f)]) == 1


def test_compare_pure_function_known_answer():
    old = {"a": "1", "b": "2", "c": "3"}
    bad = G.compare(old, {"a": "1", "b": "X", "d": "4"})
    assert sorted(bad) == sorted(["изменён: b", "исчез: c", "новый в охраняемом каталоге: d"])


def test_battle_guarded_files_not_touched_by_scan():
    ck = [p for p in (Path(__file__).resolve().parents[1] / "docs/otchety/harj_x1/CHECKPOINT.json", Path(__file__).resolve().parents[1] / "docs/otchety/harj_x1/ALL_TRIALS.csv") if p.exists()]
    h0 = [hashlib.sha256(p.read_bytes()).hexdigest() for p in ck]
    G.team_scan("A")
    assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in ck] == h0
