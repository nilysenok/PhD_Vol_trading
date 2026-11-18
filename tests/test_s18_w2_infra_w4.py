"""W4-INFRA-T: волна W4 (команда O) в обобщённых `w1_reg` / `w1_guard` / `w1_queue` (таблица `WAVE_TEAMS`, `wave_cfg`): строка `W4-N:` на временном плане, база — ключи `S.W3.*`, ключ `S.W4.O.registered`,
снимок guard W4 охраняет W1, W2 и W3. Волна — глобальное состояние: фикстура возвращает W1 (№ 43/52). Только копии в tmp_path. Модули — боевые или копии из `W1_MUT_DIR`."""
import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest
from w1_reg_common import RG, chk, dump, reg, rewrite_reg, sha, snap, team as _team
from w1_reg_common import world as w1world

LINE4 = "W4-N: base_n=1005 base_nw=3715 res=6 res_w=12 rmax=6"
N4, NW4 = 1005 + 6, 3715 + 12


def _load(name):
    d = os.environ.get("W1_MUT_DIR")
    if d and (Path(d) / (name + ".py")).exists():
        spec = importlib.util.spec_from_file_location(name + "_w4t", Path(d) / (name + ".py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    return importlib.import_module("models_v2.s18." + name)


G, Q = _load("w1_guard"), _load("w1_queue")


@pytest.fixture(autouse=True)
def _wave_isolation():
    assert RG.WAVE[0] == "W1" and G.WAVE[0] == "W1", "волна протекла из предыдущего теста (№ 43/52)"
    yield
    RG.use_wave("W1")
    G.WAVE[0] = "W1"


def plan(tmp, text=None):
    p = tmp / "W4_STAT_PLAN.md"
    p.write_text(LINE4 + "\n" if text is None else text, encoding="utf-8")
    return p


def world(tmp, extra=None, w3=True):
    w = w1world(tmp)
    base = {"S.W1.A.registered": dict(n=933, n_wide=3571, rows=1), "S.W2.G.registered": dict(n=981, n_wide=3667, rows=3), "plain": {"x": 1}}
    if w3:
        base["S.W3.K.registered"] = dict(n=1005, n_wide=3715, rows=3)        # база W4 — N волны W3
    w["ckpt"].write_text(dump({**base, **(extra or {})}), encoding="utf-8")
    return w


def team_o(w, ids=None):
    kw = _team(w, "O", ids)
    rewrite_reg(kw, lambda m: [r.update(role="main" if i == 0 else "ctrl") for i, r in enumerate(m["rows"])])
    return kw


def k4(kw):
    return json.loads(kw["ckpt"].read_text(encoding="utf-8"))["S.W4.O.registered"]


def test_wave_cfg_and_table():
    W = RG.W2                                                   # боевой модуль или копия мутанта
    assert W.WAVE_TEAMS["W4"] == "O" and W.wave_cfg("W4")[0] == ("O",) and W.wave_cfg("W4")[3].name == "W4_STAT_PLAN.md" and W.wave_cfg("W4")[2].name == "W4"
    assert W.PREV["W4"] == "S.W3." and W.PREV["W3"] == "S.W2." and W.PREV["W2"] == "S.W1." and "O" in W.LATER_TEAMS


def test_known_answer_n_from_w4_line_key_and_plan_sha(tmp_path):
    p = plan(tmp_path)
    RG.use_wave("W4", p)
    assert RG.WAVE[0] == "W4" and RG.TEAMS == ("O",) and RG.key_of("O") == "S.W4.O.registered"
    kw = team_o(world(tmp_path))
    assert reg(kw) == 3
    k = k4(kw)
    assert (k["n"], k["n_wide"], k["n_base"], k["n_wide_base"], k["rows"]) == (N4, NW4, 1005, 3715, 3) and k["plan_sha256"] == sha(p) and chk(kw) == []


@pytest.mark.parametrize("rows,used,ok", [(6, 0, True), (7, 0, False), (3, 3, True), (4, 3, False), (1, 5, True), (1, 6, False)])
def test_rmax_6_and_reserve_6(tmp_path, rows, used, ok):
    RG.use_wave("W4", plan(tmp_path))
    kw = team_o(world(tmp_path, extra={"S.W4.P.registered": dict(n=N4, n_wide=NW4, rows=used)} if used else None), ["O%d" % i for i in range(rows)])
    before = snap(kw)
    if ok:
        reg(kw)
        return
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


@pytest.mark.parametrize("name", ["no_w3_key", "w2_keys_only", "w3_key_n_1004", "w3_key_wide_wrong", "other_key_above_base"])
def test_base_of_w4_is_s_w3_keys(tmp_path, name):
    RG.use_wave("W4", plan(tmp_path))
    w = world(tmp_path, w3=name not in ("no_w3_key", "w2_keys_only"))
    cp = json.loads(w["ckpt"].read_text(encoding="utf-8"))
    cp.update({"w3_key_n_1004": {"S.W3.K.registered": dict(n=1004, n_wide=3715, rows=3)}, "w3_key_wide_wrong": {"S.W3.K.registered": dict(n=1005, n_wide=3667, rows=3)},
               "other_key_above_base": {"S.AA.registered": dict(n=1100, n_wide=3000)}}.get(name, {}))
    w["ckpt"].write_text(dump(cp), encoding="utf-8")
    kw = team_o(w)
    before = snap(kw)
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


def test_w3_base_w2_keys_do_not_satisfy_w4_and_w4_keys_do_not_count_for_w3(tmp_path):
    p3 = tmp_path / "W3_STAT_PLAN.md"
    p3.write_text("W3-N: base_n=981 base_nw=3667 res=24 res_w=48 rmax=6\n", encoding="utf-8")
    RG.use_wave("W3", p3)                                       # W3 после W4-ключа: ключ следующей волны с N выше базы W3 — отказ (более поздний блок)
    w = world(tmp_path, extra={"S.W4.O.registered": dict(n=N4, n_wide=NW4, rows=1)}, w3=False)
    kw = _team(w, "L")
    rewrite_reg(kw, lambda m: [r.update(role="main" if i == 0 else "ctrl") for i, r in enumerate(m["rows"])])
    with pytest.raises(SystemExit):
        reg(kw)


@pytest.mark.parametrize("text", [None, "# нет\n", "W3-N: base_n=1005 base_nw=3715 res=6 res_w=12 rmax=6\n", "W4-N: base_n=1005 base_nw=3715 res=6 res_w=12\n", "W4-N: base_n=1005 base_nw=3715 res=4 res_w=8 rmax=6\n"])
def test_w4_plan_without_valid_line_refuses_and_wave_stays(tmp_path, text):
    p = tmp_path / "W4_STAT_PLAN.md"
    if text is not None:
        p.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit):
        RG.use_wave("W4", p)
    assert RG.WAVE[0] == "W1" and RG.TEAMS == tuple("ABCDEF")


def test_team_o_refused_in_other_waves_and_other_teams_in_w4(tmp_path):
    w = world(tmp_path)
    o, k = team_o(w), _team(w, "K")
    with pytest.raises(SystemExit):
        reg(o)                                                  # W1: O не принимается
    RG.use_wave("W4", plan(tmp_path))
    with pytest.raises(SystemExit):
        reg(k)                                                  # W4: K не принимается


def test_w1_restored_after_w4(tmp_path):
    RG.use_wave("W4", plan(tmp_path))
    RG.use_wave("W1")
    assert RG.TEAMS == tuple("ABCDEF") and (RG.W1_RES, RG.W1_RMAX, RG.W1_BASE_N) == (48, 8, 885) and RG.WAVE[0] == "W1" and RG.DOCS.name == "W1"


# ---- guard / queue ----
def test_guard_team_o_only_with_wave_w4(capsys):
    rc = G.main(["--wave", "W4", "--team", "O"])
    out = capsys.readouterr().out
    assert rc in (0, 1) and out.startswith("team O:") and "∉" not in out
    for wave in ("W1", "W2", "W3"):
        assert G.main(["--wave", wave, "--team", "O"]) == 1 and "∉" in capsys.readouterr().out
    for x in "AGK":
        assert G.main(["--wave", "W4", "--team", x]) == 1 and "∉ O" in capsys.readouterr().out
    assert G.main(["--wave", "W15", "--team", "O"]) == 2


def test_guard_scan_w4_paths_and_imports(tmp_path):
    d = tmp_path / "models_v2/s18"
    d.mkdir(parents=True)

    def scan(body):
        (d / "wo_m.py").write_text("from pathlib import Path\n" + body, encoding="utf-8")
        return G.team_scan("O", root=tmp_path)
    assert scan('def f(df):\n    df.to_parquet("data/regen/harj_struct/W4/O/x.parquet")\n') == []
    for body in ('def f(df):\n    df.to_parquet("data/regen/harj_struct/W3/K/x.parquet")\n', 'def f(df):\n    df.to_parquet("data/regen/harj_struct/W4/P/x.parquet")\n'):
        assert scan(body) != [], body                            # чужой каталог — нарушение
    assert scan("from models_v2.s18 import wk_core\nfrom models_v2.s18 import wo_core\n") == []      # модули предыдущих волн и свои — можно


@pytest.fixture
def guarded(tmp_path, monkeypatch):
    t = tmp_path
    for w in ("W1", "W2", "W3", "W4"):
        (t / "data/regen/harj_struct" / w / "x").mkdir(parents=True)
        (t / "data/regen/harj_struct" / w / "x" / "r.parquet").write_bytes(w.encode())
        (t / "docs/otchety/harj_struct" / w).mkdir(parents=True)
        (t / "docs/otchety/harj_struct" / w / "SUMMARY.csv").write_text(w)
    (t / "data/regen/harj_struct/R").mkdir(parents=True)
    (t / "docs/otchety/harj_x1").mkdir(parents=True)
    (t / "models_v2/s18").mkdir(parents=True)
    (t / "data/regen/harj_struct/R/rck.parquet").write_bytes(b"r")
    (t / "docs/otchety/harj_x1/CHECKPOINT.json").write_text("{}")
    for m in ("r_walk", "w1_eval", "wa_core", "wg_core", "wk_core", "wo_free"):
        (t / "models_v2/s18" / (m + ".py")).write_text("x = 1\n")
    for a, v in (("ROOT", t), ("H", t / "data/regen"), ("DIRS", [t / "data/regen/harj_struct/R"]), ("FILES", [t / "docs/otchety/harj_x1/CHECKPOINT.json"])):
        monkeypatch.setattr(G, a, v)
    return t


def test_snapshot_w4_guards_w1_w2_w3_but_not_own_wave_and_each_wave_guards_only_earlier(guarded):
    snaps = {}
    for w in ("W1", "W2", "W3", "W4"):
        G.WAVE[0] = w
        snaps[w] = set(G.snapshot())
    res = lambda w: "data/regen/harj_struct/%s/x/r.parquet" % w
    doc = lambda w: "docs/otchety/harj_struct/%s/SUMMARY.csv" % w
    assert not any(res(w) in snaps["W1"] or doc(w) in snaps["W1"] for w in ("W1", "W2", "W3", "W4"))
    assert res("W1") in snaps["W2"] and res("W2") not in snaps["W2"] and doc("W1") in snaps["W2"]
    assert res("W2") in snaps["W3"] and res("W3") not in snaps["W3"] and "models_v2/s18/wg_core.py" in snaps["W3"] and "models_v2/s18/wk_core.py" not in snaps["W3"]
    assert all(res(w) in snaps["W4"] and doc(w) in snaps["W4"] for w in ("W1", "W2", "W3")) and res("W4") not in snaps["W4"] and doc("W4") not in snaps["W4"]
    assert {"models_v2/s18/w1_eval.py", "models_v2/s18/wa_core.py", "models_v2/s18/wg_core.py", "models_v2/s18/wk_core.py"} <= snaps["W4"] and "models_v2/s18/wo_free.py" not in snaps["W4"]


@pytest.mark.parametrize("what", ["w1", "w2", "w3"])
def test_compare_w4_catches_changes_in_w1_w2_w3_results_but_not_own_dir(guarded, what):
    G.WAVE[0] = "W4"
    s = G.snapshot()
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what[1])).write_bytes(b"zz")
    assert G.compare(s, G.snapshot()) != []
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what[1])).write_bytes(("W" + what[1]).encode())
    (guarded / "data/regen/harj_struct/W4/x/r.parquet").write_bytes(b"own")
    assert G.compare(s, G.snapshot()) == []                     # свои выходы W4 — рабочие


@pytest.fixture
def q(tmp_path, monkeypatch):
    base = tmp_path / "W1"
    for a, v in (("BASE", base), ("LOG", base / "queue.log"), ("SLOTS", base / ".slots"), ("ROOT", tmp_path)):
        monkeypatch.setattr(Q, a, v)
    monkeypatch.setattr(Q, "refuse_reason", lambda path=None: "")
    return dict(cmd=[sys.executable, "-c", "pass"])


def test_queue_o_only_with_wave_w4(q):
    assert all(Q.run("O", 1, 4, 0.0, q["cmd"], w) == 3 for w in ("W1", "W2", "W3", "W9"))
    assert Q.run("O", 1, 4, 0.0, q["cmd"]) == 3
    assert Q.run("O", 1, 4, 0.0, q["cmd"], "W4") == 0 and "\tO\t" in Q.LOG.read_text(encoding="utf-8")
    assert all(Q.run(x, 1, 4, 0.0, q["cmd"], "W4") == 3 for x in "GKP")
    assert Q.main(["run", "--team", "O", "--threads", "1", "--wave", "W4", "--"] + q["cmd"]) == 0
    assert Q.main(["run", "--team", "O", "--threads", "1", "--"] + q["cmd"]) == 3
