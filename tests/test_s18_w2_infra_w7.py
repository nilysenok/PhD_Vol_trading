"""W7-INFRA-T: волна W7 (команда R) в обобщённых `w1_reg` / `w1_guard` / `w1_queue` (таблица `WAVE_TEAMS`, `wave_cfg`): строка `W7-N:` на временном плане (только tmp_path), база — ключи `S.W6.*`,
ключ `S.W7.R.registered`, снимок guard W7 охраняет W1…W6 (в том числе модули `wq_`, не `wr_`). Волна — глобальное состояние: фикстура возвращает W1 (№ 43/52). Подмены — monkeypatch; модули — боевые или копии из `W1_MUT_DIR`.
Последний тест сверяет sha боевых CHECKPOINT / ALL_TRIALS и файлов docs/W1…W6 с моментом импорта (W7 исключён: туда пишет команда R)."""
import hashlib
import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest
from w1_reg_common import RG, chk, dump, reg, rewrite_reg, sha, snap, team as _team
from w1_reg_common import world as w1world

LINE7 = "W7-N: base_n=1026 base_nw=3757 res=1 res_w=2 rmax=1"
N7, NW7 = 1026 + 1, 3757 + 2
ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    d = os.environ.get("W1_MUT_DIR")
    if d and (Path(d) / (name + ".py")).exists():
        spec = importlib.util.spec_from_file_location(name + "_w7t", Path(d) / (name + ".py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    return importlib.import_module("models_v2.s18." + name)


G, Q = _load("w1_guard"), _load("w1_queue")


def _real_state():
    fs = [Path(RG.CKPT), Path(RG.TRIALS)] + [p for w in range(1, 7) for p in sorted((ROOT / ("docs/otchety/harj_struct/W%d" % w)).rglob("*")) if p.is_file()]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in fs if p.exists()}


REAL0 = _real_state()


@pytest.fixture(autouse=True)
def _wave_isolation():
    assert RG.WAVE[0] == "W1" and G.WAVE[0] == "W1", "волна протекла из предыдущего теста (№ 43/52)"
    yield
    RG.use_wave("W1")
    G.WAVE[0] = "W1"


def plan(tmp, text=None):
    p = tmp / "W7_STAT_PLAN.md"
    p.write_text(LINE7 + "\n" if text is None else text, encoding="utf-8")
    return p


def world(tmp, extra=None, w6=True):
    w = w1world(tmp)
    base = {"S.W1.A.registered": dict(n=933, n_wide=3571, rows=1), "S.W5.P.registered": dict(n=1022, n_wide=3749, rows=3), "plain": {"x": 1}}
    if w6:
        base["S.W6.Q.registered"] = dict(n=1026, n_wide=3757, rows=4)      # база W7 — N волны W6
    w["ckpt"].write_text(dump({**base, **(extra or {})}), encoding="utf-8")
    return w


def team_r(w, ids=None):
    kw = _team(w, "R", ids)
    rewrite_reg(kw, lambda m: [r.update(role="main" if i == 0 else "ctrl") for i, r in enumerate(m["rows"])])
    return kw


def test_wave_cfg_and_table():
    W = RG.W2
    assert W.WAVE_TEAMS["W7"] == "R" and W.WAVE_TEAMS["W6"] == "Q" and W.wave_cfg("W7")[0] == ("R",)
    assert W.wave_cfg("W7")[3].name == "W7_STAT_PLAN.md" and W.wave_cfg("W7")[2].name == "W7" and W.wave_cfg("W7")[1].name == "W7"
    assert W.PREV["W7"] == "S.W6." and W.PREV["W6"] == "S.W5." and "R" in W.LATER_TEAMS and "Q" in W.LATER_TEAMS


def test_known_answer_n_from_w7_line_key_and_plan_sha(tmp_path):
    p = plan(tmp_path)
    RG.use_wave("W7", p)
    assert RG.WAVE[0] == "W7" and RG.TEAMS == ("R",) and RG.key_of("R") == "S.W7.R.registered"
    kw = team_r(world(tmp_path), ["R0"])
    assert reg(kw) == 1
    k = json.loads(kw["ckpt"].read_text(encoding="utf-8"))["S.W7.R.registered"]
    assert (k["n"], k["n_wide"], k["n_base"], k["n_wide_base"], k["rows"]) == (N7, NW7, 1026, 3757, 1) and k["plan_sha256"] == sha(p) and chk(kw) == []


@pytest.mark.parametrize("rows,used,ok", [(1, 0, True), (2, 0, False), (1, 1, True), (1, 2, False)])
def test_rmax_1_and_reserve_sum_over_all_s_w7(tmp_path, rows, used, ok):
    """Условный план res=2 при rmax=1 (боевой res=1 = rmax маскирует мутант «rmax не проверяется» резервом): rmax и резерв проверяются независимо."""
    RG.use_wave("W7", plan(tmp_path, "W7-N: base_n=1026 base_nw=3757 res=2 res_w=4 rmax=1\n"))
    extra = {"S.W7.X.registered": dict(n=N7 + 1, n_wide=NW7 + 2, rows=used)} if used else None      # чужая запись той же волны: Σ rows по всем S.W7.*
    kw = team_r(world(tmp_path, extra=extra), ["R%d" % i for i in range(rows)])
    before = snap(kw)
    if ok:
        reg(kw)
        return
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


@pytest.mark.parametrize("name", ["no_w6_key", "w5_keys_only", "w6_key_n_1022", "w6_key_wide_wrong", "other_key_above_base"])
def test_base_of_w7_is_s_w6_keys(tmp_path, name):
    RG.use_wave("W7", plan(tmp_path))
    w = world(tmp_path, w6=name not in ("no_w6_key", "w5_keys_only"))
    cp = json.loads(w["ckpt"].read_text(encoding="utf-8"))
    cp.update({"w6_key_n_1022": {"S.W6.Q.registered": dict(n=1022, n_wide=3757, rows=4)}, "w6_key_wide_wrong": {"S.W6.Q.registered": dict(n=1026, n_wide=3749, rows=4)},
               "other_key_above_base": {"S.AA.registered": dict(n=1100, n_wide=3000)}}.get(name, {}))
    w["ckpt"].write_text(dump(cp), encoding="utf-8")
    kw = team_r(w, ["R0"])
    before = snap(kw)
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


@pytest.mark.parametrize("text", [None, "# нет\n", "W6-N: base_n=1026 base_nw=3757 res=1 res_w=2 rmax=1\n", "W7-N: base_n=1026 base_nw=3757 res=1 res_w=2\n",
                                  "W7-N: base_n=1026 base_nw=3757 res=1 res_w=2 rmax=2\n", "W7-N: base_n=1026 base_nw=3757 res=1 res_w=2 rmax=0\n"])
def test_w7_plan_without_valid_line_refuses_and_wave_stays(tmp_path, text):
    p = tmp_path / "W7_STAT_PLAN.md"            # None — плана нет; rmax=2 при res=1 — rmax > res; rmax=0; W6-N — чужая метка волны
    if text is not None:
        p.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit):
        RG.use_wave("W7", p)
    assert RG.WAVE[0] == "W1" and RG.TEAMS == tuple("ABCDEF")


def test_team_r_refused_in_other_waves_and_other_teams_in_w7(tmp_path):
    w = world(tmp_path)
    r, q = team_r(w, ["R0"]), _team(w, "Q")
    with pytest.raises(SystemExit):
        reg(r)
    RG.use_wave("W7", plan(tmp_path))
    with pytest.raises(SystemExit):
        reg(q)


@pytest.fixture
def guarded(tmp_path, monkeypatch):
    t = tmp_path
    for w in ("W1", "W2", "W3", "W4", "W5", "W6", "W7"):
        (t / "data/regen/harj_struct" / w / "x").mkdir(parents=True)
        (t / "data/regen/harj_struct" / w / "x" / "r.parquet").write_bytes(w.encode())
        (t / "docs/otchety/harj_struct" / w).mkdir(parents=True)
        (t / "docs/otchety/harj_struct" / w / "SUMMARY.csv").write_text(w)
    (t / "models_v2/s18").mkdir(parents=True)
    for m in ("w1_eval", "wa_core", "wo_core", "wp_core", "wq_core", "wr_free"):
        (t / "models_v2/s18" / (m + ".py")).write_text("x = 1\n")
    for a, v in (("ROOT", t), ("H", t / "data/regen"), ("DIRS", []), ("FILES", [])):
        monkeypatch.setattr(G, a, v)
    return t


def _check_w7(s):
    res = lambda w: "data/regen/harj_struct/%s/x/r.parquet" % w
    doc = lambda w: "docs/otchety/harj_struct/%s/SUMMARY.csv" % w
    assert all(res(w) in s and doc(w) in s for w in ("W1", "W2", "W3", "W4", "W5", "W6")) and res("W7") not in s and doc("W7") not in s
    assert "models_v2/s18/wq_core.py" in s and "models_v2/s18/wr_free.py" not in s and "models_v2/s18/wp_core.py" in s


def test_snapshot_w7_guards_w1_to_w6_incl_wq_modules_but_not_own_wave(guarded):
    G.WAVE[0] = "W7"
    _check_w7(set(G.snapshot()))


def test_mutation_earlier_le_instead_of_lt_is_caught(guarded, monkeypatch):
    def earlier_le(wave):
        k = int(wave[1:])
        ws = ["W1"] + [w for w in G.WAVE_TEAMS if int(w[1:]) <= k]       # мутант: `<` → `<=`
        mods = tuple(p for w in ws for p in (G.W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in G.WAVE_TEAMS[w])))
        return [d for w in ws for d in (G.H / "harj_struct" / w, G.ROOT / "docs/otchety/harj_struct" / w)], mods
    monkeypatch.setattr(G, "_earlier", earlier_le)
    G.WAVE[0] = "W7"
    with pytest.raises(AssertionError):
        _check_w7(set(G.snapshot()))


@pytest.mark.parametrize("what", ["1", "2", "3", "4", "5", "6"])
def test_compare_w7_catches_changes_in_w1_to_w6_but_not_own_dir(guarded, what):
    G.WAVE[0] = "W7"
    s = G.snapshot()
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what)).write_bytes(b"zz")
    assert G.compare(s, G.snapshot()) != []
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what)).write_bytes(("W" + what).encode())
    (guarded / "data/regen/harj_struct/W7/x/r.parquet").write_bytes(b"own")
    assert G.compare(s, G.snapshot()) == []


def test_compare_w7_catches_change_in_wq_module_not_wr(guarded):
    G.WAVE[0] = "W7"
    s = G.snapshot()
    (guarded / "models_v2/s18/wr_free.py").write_text("x = 2\n")
    assert G.compare(s, G.snapshot()) == []
    (guarded / "models_v2/s18/wq_core.py").write_text("x = 2\n")
    assert any("wq_core" in b for b in G.compare(s, G.snapshot()))


def test_guard_team_r_scan_and_foreign_import(tmp_path, capsys):
    assert G.main(["--wave", "W7", "--team", "R"]) in (0, 1) and capsys.readouterr().out.startswith("team R:")
    assert G.main(["--wave", "W7", "--team", "Q"]) == 1 and "∉ R" in capsys.readouterr().out
    assert G.main(["--wave", "W6", "--team", "R"]) == 1 and "∉ Q" in capsys.readouterr().out
    d = tmp_path / "models_v2/s18"
    d.mkdir(parents=True)
    (d / "wr_m.py").write_text("from models_v2.s18 import wq_core\nfrom models_v2.s18 import wr_core\n", encoding="utf-8")
    assert G.team_scan("R", root=tmp_path) == []                 # единственная команда: фильтр чужих — только в Q-подобных
    (d / "wr_m.py").write_text('from pathlib import Path\ndef f(df):\n    df.to_parquet("data/regen/harj_struct/W6/Q/x.parquet")\n', encoding="utf-8")
    assert G.team_scan("R", root=tmp_path) != []


@pytest.fixture
def q(tmp_path, monkeypatch):
    base = tmp_path / "W1"
    for a, v in (("BASE", base), ("LOG", base / "queue.log"), ("SLOTS", base / ".slots"), ("ROOT", tmp_path)):
        monkeypatch.setattr(Q, a, v)
    monkeypatch.setattr(Q, "refuse_reason", lambda path=None: "")
    return dict(cmd=[sys.executable, "-c", "pass"])


def test_queue_r_only_with_wave_w7(q):
    assert all(Q.run("R", 1, 4, 0.0, q["cmd"], w) == 3 for w in ("W1", "W2", "W6", "W9"))
    assert Q.run("Q", 1, 4, 0.0, q["cmd"], "W7") == 3
    assert Q.run("R", 1, 4, 0.0, q["cmd"], "W7") == 0 and "\tR\t" in Q.LOG.read_text(encoding="utf-8")
    assert Q.run("Q", 1, 4, 0.0, q["cmd"], "W6") == 0
    assert Q.main(["run", "--team", "R", "--threads", "1", "--wave", "W7", "--"] + q["cmd"]) == 0
    assert Q.main(["run", "--team", "R", "--threads", "1", "--"] + q["cmd"]) == 3


def test_zz_real_files_untouched_by_this_module():
    assert _real_state() == REAL0
