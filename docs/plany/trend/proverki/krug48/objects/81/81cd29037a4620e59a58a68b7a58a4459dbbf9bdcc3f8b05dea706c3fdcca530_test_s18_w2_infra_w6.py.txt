"""W6-INFRA-T: волна W6 (команда Q) в обобщённых `w1_reg` / `w1_guard` / `w1_queue` (таблица `WAVE_TEAMS`, `wave_cfg`): строка `W6-N:` на временном плане (только tmp_path), база — ключи `S.W5.*`,
ключ `S.W6.Q.registered`, снимок guard W6 охраняет W1…W5 (в том числе модули `wp_`, не `wq_`). Волна — глобальное состояние: фикстура возвращает W1 (№ 43/52). Подмены — monkeypatch; модули — боевые или копии из `W1_MUT_DIR`.
Последний тест сверяет sha боевых CHECKPOINT / ALL_TRIALS и файлов docs/W1…W5 с моментом импорта (W6 исключён: туда пишет команда Q)."""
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

LINE6 = "W6-N: base_n=1022 base_nw=3749 res=6 res_w=12 rmax=4"
N6, NW6 = 1022 + 6, 3749 + 12
ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    d = os.environ.get("W1_MUT_DIR")
    if d and (Path(d) / (name + ".py")).exists():
        spec = importlib.util.spec_from_file_location(name + "_w6t", Path(d) / (name + ".py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    return importlib.import_module("models_v2.s18." + name)


G, Q = _load("w1_guard"), _load("w1_queue")


def _real_state():
    fs = [Path(RG.CKPT), Path(RG.TRIALS)] + [p for w in range(1, 6) for p in sorted((ROOT / ("docs/otchety/harj_struct/W%d" % w)).rglob("*")) if p.is_file()]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in fs if p.exists()}


REAL0 = _real_state()


@pytest.fixture(autouse=True)
def _wave_isolation():
    assert RG.WAVE[0] == "W1" and G.WAVE[0] == "W1", "волна протекла из предыдущего теста (№ 43/52)"
    yield
    RG.use_wave("W1")
    G.WAVE[0] = "W1"


def plan(tmp, text=None):
    p = tmp / "W6_STAT_PLAN.md"
    p.write_text(LINE6 + "\n" if text is None else text, encoding="utf-8")
    return p


def world(tmp, extra=None, w5=True):
    w = w1world(tmp)
    base = {"S.W1.A.registered": dict(n=933, n_wide=3571, rows=1), "S.W4.O.registered": dict(n=1017, n_wide=3739, rows=3), "plain": {"x": 1}}
    if w5:
        base["S.W5.P.registered"] = dict(n=1022, n_wide=3749, rows=3)      # база W6 — N волны W5
    w["ckpt"].write_text(dump({**base, **(extra or {})}), encoding="utf-8")
    return w


def team_q(w, ids=None):
    kw = _team(w, "Q", ids)
    rewrite_reg(kw, lambda m: [r.update(role="main" if i == 0 else "ctrl") for i, r in enumerate(m["rows"])])
    return kw


def test_wave_cfg_and_table():
    W = RG.W2
    assert W.WAVE_TEAMS["W6"] == "Q" and W.WAVE_TEAMS["W5"] == "P" and W.wave_cfg("W6")[0] == ("Q",)
    assert W.wave_cfg("W6")[3].name == "W6_STAT_PLAN.md" and W.wave_cfg("W6")[2].name == "W6" and W.wave_cfg("W6")[1].name == "W6"
    assert W.PREV["W6"] == "S.W5." and W.PREV["W5"] == "S.W4." and "Q" in W.LATER_TEAMS and "P" in W.LATER_TEAMS


def test_known_answer_n_from_w6_line_key_and_plan_sha(tmp_path):
    p = plan(tmp_path)
    RG.use_wave("W6", p)
    assert RG.WAVE[0] == "W6" and RG.TEAMS == ("Q",) and RG.key_of("Q") == "S.W6.Q.registered"
    kw = team_q(world(tmp_path))
    assert reg(kw) == 3
    k = json.loads(kw["ckpt"].read_text(encoding="utf-8"))["S.W6.Q.registered"]
    assert (k["n"], k["n_wide"], k["n_base"], k["n_wide_base"], k["rows"]) == (N6, NW6, 1022, 3749, 3) and k["plan_sha256"] == sha(p) and chk(kw) == []


@pytest.mark.parametrize("rows,used,ok", [(4, 0, True), (5, 0, False), (3, 3, True), (4, 3, False), (1, 5, True), (1, 6, False)])
def test_rmax_4_and_reserve_6_sum_over_all_s_w6(tmp_path, rows, used, ok):
    RG.use_wave("W6", plan(tmp_path))
    extra = {"S.W6.X.registered": dict(n=N6, n_wide=NW6, rows=used)} if used else None      # чужая запись той же волны: Σ rows по всем S.W6.*
    kw = team_q(world(tmp_path, extra=extra), ["Q%d" % i for i in range(rows)] if rows <= 4 else ["Q%d" % i for i in range(rows)])
    before = snap(kw)
    if ok:
        reg(kw)
        return
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


@pytest.mark.parametrize("name", ["no_w5_key", "w4_keys_only", "w5_key_n_1017", "w5_key_wide_wrong", "other_key_above_base"])
def test_base_of_w6_is_s_w5_keys(tmp_path, name):
    RG.use_wave("W6", plan(tmp_path))
    w = world(tmp_path, w5=name not in ("no_w5_key", "w4_keys_only"))
    cp = json.loads(w["ckpt"].read_text(encoding="utf-8"))
    cp.update({"w5_key_n_1017": {"S.W5.P.registered": dict(n=1017, n_wide=3749, rows=3)}, "w5_key_wide_wrong": {"S.W5.P.registered": dict(n=1022, n_wide=3739, rows=3)},
               "other_key_above_base": {"S.AA.registered": dict(n=1100, n_wide=3000)}}.get(name, {}))
    w["ckpt"].write_text(dump(cp), encoding="utf-8")
    kw = team_q(w)
    before = snap(kw)
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


@pytest.mark.parametrize("text", [None, "# нет\n", "W5-N: base_n=1022 base_nw=3749 res=6 res_w=12 rmax=4\n", "W6-N: base_n=1022 base_nw=3749 res=6 res_w=12\n",
                                  "W6-N: base_n=1022 base_nw=3749 res=3 res_w=12 rmax=4\n", "W6-N: base_n=1022 base_nw=3749 res=6 res_w=12 rmax=0\n"])
def test_w6_plan_without_valid_line_refuses_and_wave_stays(tmp_path, text):
    p = tmp_path / "W6_STAT_PLAN.md"            # None — плана нет; res=3 при rmax=4 — rmax > res; rmax=0; W5-N — чужая метка волны
    if text is not None:
        p.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit):
        RG.use_wave("W6", p)
    assert RG.WAVE[0] == "W1" and RG.TEAMS == tuple("ABCDEF")


def test_team_q_refused_in_other_waves_and_other_teams_in_w6(tmp_path):
    w = world(tmp_path)
    q, p = team_q(w), _team(w, "P")
    with pytest.raises(SystemExit):
        reg(q)
    RG.use_wave("W6", plan(tmp_path))
    with pytest.raises(SystemExit):
        reg(p)


@pytest.fixture
def guarded(tmp_path, monkeypatch):
    t = tmp_path
    for w in ("W1", "W2", "W3", "W4", "W5", "W6"):
        (t / "data/regen/harj_struct" / w / "x").mkdir(parents=True)
        (t / "data/regen/harj_struct" / w / "x" / "r.parquet").write_bytes(w.encode())
        (t / "docs/otchety/harj_struct" / w).mkdir(parents=True)
        (t / "docs/otchety/harj_struct" / w / "SUMMARY.csv").write_text(w)
    (t / "models_v2/s18").mkdir(parents=True)
    for m in ("w1_eval", "wa_core", "wo_core", "wp_core", "wq_free"):
        (t / "models_v2/s18" / (m + ".py")).write_text("x = 1\n")
    for a, v in (("ROOT", t), ("H", t / "data/regen"), ("DIRS", []), ("FILES", [])):
        monkeypatch.setattr(G, a, v)
    return t


def _check_w6(s):
    res = lambda w: "data/regen/harj_struct/%s/x/r.parquet" % w
    doc = lambda w: "docs/otchety/harj_struct/%s/SUMMARY.csv" % w
    assert all(res(w) in s and doc(w) in s for w in ("W1", "W2", "W3", "W4", "W5")) and res("W6") not in s and doc("W6") not in s
    assert "models_v2/s18/wp_core.py" in s and "models_v2/s18/wq_free.py" not in s and "models_v2/s18/wo_core.py" in s


def test_snapshot_w6_guards_w1_to_w5_incl_wp_modules_but_not_own_wave(guarded):
    G.WAVE[0] = "W6"
    _check_w6(set(G.snapshot()))


def test_mutation_earlier_le_instead_of_lt_is_caught(guarded, monkeypatch):
    def earlier_le(wave):
        k = int(wave[1:])
        ws = ["W1"] + [w for w in G.WAVE_TEAMS if int(w[1:]) <= k]       # мутант: `<` → `<=`
        mods = tuple(p for w in ws for p in (G.W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in G.WAVE_TEAMS[w])))
        return [d for w in ws for d in (G.H / "harj_struct" / w, G.ROOT / "docs/otchety/harj_struct" / w)], mods
    monkeypatch.setattr(G, "_earlier", earlier_le)
    G.WAVE[0] = "W6"
    with pytest.raises(AssertionError):
        _check_w6(set(G.snapshot()))


@pytest.mark.parametrize("what", ["1", "2", "3", "4", "5"])
def test_compare_w6_catches_changes_in_w1_to_w5_but_not_own_dir(guarded, what):
    G.WAVE[0] = "W6"
    s = G.snapshot()
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what)).write_bytes(b"zz")
    assert G.compare(s, G.snapshot()) != []
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what)).write_bytes(("W" + what).encode())
    (guarded / "data/regen/harj_struct/W6/x/r.parquet").write_bytes(b"own")
    assert G.compare(s, G.snapshot()) == []


def test_compare_w6_catches_change_in_wp_module_not_wq(guarded):
    G.WAVE[0] = "W6"
    s = G.snapshot()
    (guarded / "models_v2/s18/wq_free.py").write_text("x = 2\n")
    assert G.compare(s, G.snapshot()) == []
    (guarded / "models_v2/s18/wp_core.py").write_text("x = 2\n")
    assert any("wp_core" in b for b in G.compare(s, G.snapshot()))


def test_guard_team_q_scan_and_foreign_import(tmp_path, capsys):
    assert G.main(["--wave", "W6", "--team", "Q"]) in (0, 1) and capsys.readouterr().out.startswith("team Q:")
    assert G.main(["--wave", "W6", "--team", "P"]) == 1 and "∉ Q" in capsys.readouterr().out
    assert G.main(["--wave", "W5", "--team", "Q"]) == 1 and "∉ P" in capsys.readouterr().out
    d = tmp_path / "models_v2/s18"
    d.mkdir(parents=True)
    (d / "wq_m.py").write_text("from models_v2.s18 import wp_core\nfrom models_v2.s18 import wq_core\n", encoding="utf-8")
    assert G.team_scan("Q", root=tmp_path) == []                 # единственная команда: фильтр чужих — только в Q-подобных
    (d / "wq_m.py").write_text('from pathlib import Path\ndef f(df):\n    df.to_parquet("data/regen/harj_struct/W5/P/x.parquet")\n', encoding="utf-8")
    assert G.team_scan("Q", root=tmp_path) != []


@pytest.fixture
def q(tmp_path, monkeypatch):
    base = tmp_path / "W1"
    for a, v in (("BASE", base), ("LOG", base / "queue.log"), ("SLOTS", base / ".slots"), ("ROOT", tmp_path)):
        monkeypatch.setattr(Q, a, v)
    monkeypatch.setattr(Q, "refuse_reason", lambda path=None: "")
    return dict(cmd=[sys.executable, "-c", "pass"])


def test_queue_q_only_with_wave_w6(q):
    assert all(Q.run("Q", 1, 4, 0.0, q["cmd"], w) == 3 for w in ("W1", "W2", "W5", "W9"))
    assert Q.run("P", 1, 4, 0.0, q["cmd"], "W6") == 3
    assert Q.run("Q", 1, 4, 0.0, q["cmd"], "W6") == 0 and "\tQ\t" in Q.LOG.read_text(encoding="utf-8")
    assert Q.run("P", 1, 4, 0.0, q["cmd"], "W5") == 0
    assert Q.main(["run", "--team", "Q", "--threads", "1", "--wave", "W6", "--"] + q["cmd"]) == 0
    assert Q.main(["run", "--team", "Q", "--threads", "1", "--"] + q["cmd"]) == 3


def test_zz_real_files_untouched_by_this_module():
    assert _real_state() == REAL0
