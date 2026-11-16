"""W3-INFRA-T (Ж-278): волна W3 в `w1_reg` / `w1_guard` / `w1_queue`: команды K…N, строка `W3-N:` плана, база — ключи `S.W2.*` (N = base), резерв 24, rmax 6, ключ `S.W3.<X>.registered`,
снимок W3 = W2 + результаты и модули W2. Переключение волны — глобальное состояние: фикстура возвращает W1 (№ 43/52). Только копии в tmp_path. Модули — боевые или копии из `W1_MUT_DIR`."""
import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest
from w1_reg_common import RG, chk, dump, reg, rewrite_reg, sha, snap, team as _team
from w1_reg_common import world as w1world

LINE3 = "W3-N: base_n=981 base_nw=3667 res=24 res_w=48 rmax=6"
N3, NW3 = 981 + 24, 3667 + 48


def _load(name):
    d = os.environ.get("W1_MUT_DIR")
    if d and (Path(d) / (name + ".py")).exists():
        spec = importlib.util.spec_from_file_location(name + "_w3t", Path(d) / (name + ".py"))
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
    p = tmp / "W3_STAT_PLAN.md"
    p.write_text(LINE3 + "\n" if text is None else text, encoding="utf-8")
    return p


def world(tmp, extra=None, w2=True):
    w = w1world(tmp)
    base = {"S.W1.A.registered": dict(n=933, n_wide=3571, rows=1), "plain": {"x": 1}}
    if w2:
        base["S.W2.G.registered"] = dict(n=981, n_wide=3667, rows=3)       # база W3 — N волны W2
    w["ckpt"].write_text(dump({**base, **(extra or {})}), encoding="utf-8")
    return w


def team(w, x, ids=None):
    kw = _team(w, x, ids)
    rewrite_reg(kw, lambda m: [r.update(role="main" if i == 0 else "ctrl") for i, r in enumerate(m["rows"])])
    return kw


def k3(kw, x="K"):
    return json.loads(kw["ckpt"].read_text(encoding="utf-8"))["S.W3.%s.registered" % x]


def test_known_answer_n_from_w3_line_key_and_plan_sha(tmp_path):
    p = plan(tmp_path)
    RG.use_wave("W3", p)
    assert RG.WAVE[0] == "W3" and RG.TEAMS == tuple("KLMN") and RG.key_of("K") == "S.W3.K.registered"
    kw = team(world(tmp_path), "K")
    assert reg(kw) == 3
    k = k3(kw)
    assert (k["n"], k["n_wide"], k["n_base"], k["n_wide_base"], k["rows"]) == (N3, NW3, 981, 3667, 3) and k["plan_sha256"] == sha(p) and chk(kw) == []
    assert "S.W2.K.registered" not in json.loads(kw["ckpt"].read_text(encoding="utf-8"))


def test_same_n_for_all_w3_teams_and_reserve_24_rmax_6(tmp_path):
    RG.use_wave("W3", plan(tmp_path))
    w = world(tmp_path)
    kws = [team(w, x, ["%s%d" % (x, i) for i in range(6)]) for x in "KLN"]      # у M main требует свои поля (правила W3 инженера) — здесь не нужен
    for kw in kws:
        reg(kw)                                                  # 6 + 6 + 6 = 18 ≤ 24
    assert all((k3(kw, kw["team"])["n"], k3(kw, kw["team"])["n_wide"]) == (N3, NW3) for kw in kws) and all(chk(kw) == [] for kw in kws)
    extra = team(w, "K", ["K9"])
    with pytest.raises(SystemExit):
        reg(extra)                                               # ключ K уже есть (и резерв исчерпан)


@pytest.mark.parametrize("rows,used,ok", [(6, 0, True), (7, 0, False), (6, 18, True), (6, 19, False), (1, 23, True), (1, 24, False)])
def test_rmax_6_and_reserve_24(tmp_path, rows, used, ok):
    RG.use_wave("W3", plan(tmp_path))
    w = world(tmp_path, extra={"S.W3.N.registered": dict(n=N3, n_wide=NW3, rows=used)} if used else None)
    kw = team(w, "K", ["K%d" % i for i in range(rows)])
    before = snap(kw)
    if ok:
        reg(kw)
        return
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


@pytest.mark.parametrize("name", ["no_w2_key", "w2_key_n_980", "w2_key_wide_wrong", "other_key_above_base", "w1_keys_only"])
def test_base_of_w3_is_s_w2_keys(tmp_path, name):
    RG.use_wave("W3", plan(tmp_path))
    w = world(tmp_path, w2=name not in ("no_w2_key", "w1_keys_only"))
    cp = json.loads(w["ckpt"].read_text(encoding="utf-8"))
    cp.update({"w2_key_n_980": {"S.W2.G.registered": dict(n=980, n_wide=3667, rows=3)}, "w2_key_wide_wrong": {"S.W2.G.registered": dict(n=981, n_wide=3571, rows=3)},
               "other_key_above_base": {"S.AA.registered": dict(n=1000, n_wide=3000)}}.get(name, {}))
    w["ckpt"].write_text(dump(cp), encoding="utf-8")
    kw = team(w, "K")
    before = snap(kw)
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


@pytest.mark.parametrize("text", [None, "# нет\n", "W2-N: base_n=981 base_nw=3667 res=24 res_w=48 rmax=6\n", "W3-N: base_n=981 base_nw=3667 res=24 res_w=48\n", "W3-N: base_n=981 base_nw=3667 res=4 res_w=8 rmax=6\n"])
def test_w3_plan_without_valid_line_refuses_and_wave_stays(tmp_path, text):
    p = tmp_path / "W3_STAT_PLAN.md"
    if text is not None:
        p.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit):
        RG.use_wave("W3", p)
    assert RG.WAVE[0] == "W1" and RG.TEAMS == tuple("ABCDEF")


def test_w2_and_w1_unchanged_around_w3(tmp_path):
    p3 = plan(tmp_path)
    p2 = tmp_path / "W2_STAT_PLAN.md"
    p2.write_text("W2-N: base_n=933 base_nw=3571 res=20 res_w=40 rmax=5\n", encoding="utf-8")
    RG.use_wave("W3", p3)
    RG.use_wave("W2", p2)
    assert RG.TEAMS == tuple("GHIJ") and RG.key_of("G") == "S.W2.G.registered" and (RG.W1_RES, RG.W1_RMAX) == (20, 5)
    RG.use_wave("W1")
    assert RG.TEAMS == tuple("ABCDEF") and (RG.W1_RES, RG.W1_RMAX, RG.W1_BASE_N) == (48, 8, 885)
    w = world(tmp_path)
    w["ckpt"].write_text(dump({"S.RR.registered": dict(n=885, n_wide=3475)}), encoding="utf-8")
    kw = team(w, "A")
    reg(kw)
    assert json.loads(w["ckpt"].read_text(encoding="utf-8"))["S.W1.A.registered"]["n"] == 933


def test_teams_by_wave_in_registrar(tmp_path):
    w = world(tmp_path)
    k, g = team(w, "K"), team(w, "G")
    with pytest.raises(SystemExit):
        reg(k)                                                   # W1: K не принимается
    RG.use_wave("W3", plan(tmp_path))
    for kw in (g, team(w, "A")):
        with pytest.raises(SystemExit):
            reg(kw)                                              # W3: G и A не принимаются


# ---- guard / queue ----
@pytest.mark.parametrize("x", list("KLMN"))
def test_guard_team_klmn_only_with_wave_w3(x, capsys):
    rc = G.main(["--wave", "W3", "--team", x])
    out = capsys.readouterr().out
    assert rc in (0, 1) and out.startswith("team %s:" % x) and "∉" not in out
    for wave in ("W1", "W2"):
        assert G.main(["--wave", wave, "--team", x]) == 1 and "∉" in capsys.readouterr().out


@pytest.mark.parametrize("x", list("ABCDEFGHIJ"))
def test_guard_other_waves_teams_refused_in_w3(x, capsys):
    assert G.main(["--wave", "W3", "--team", x]) == 1 and "∉ K…N" in capsys.readouterr().out


def test_guard_scan_w3_paths_and_imports(tmp_path):
    d = tmp_path / "models_v2/s18"
    d.mkdir(parents=True)

    def scan(body, x="K"):
        (d / ("w%s_m.py" % x.lower())).write_text("from pathlib import Path\n" + body, encoding="utf-8")
        return G.team_scan(x, root=tmp_path)
    assert scan('def f(df):\n    df.to_parquet("data/regen/harj_struct/W3/K/x.parquet")\n') == []
    for body in ('def f(df):\n    df.to_parquet("data/regen/harj_struct/W3/L/x.parquet")\n', 'def f(df):\n    df.to_parquet("data/regen/harj_struct/W2/G/x.parquet")\n', "from models_v2.s18 import wl_core\n"):
        assert scan(body), body
    assert scan("from models_v2.s18 import wk_core\nfrom models_v2.s18 import wg_core\nfrom models_v2.s18 import w1_eval\n") == []      # свои и предыдущих волн — можно


@pytest.fixture
def guarded(tmp_path, monkeypatch):
    t = tmp_path
    for dd in ("data/regen/harj_struct/R", "data/regen/harj_struct/W1/A", "data/regen/harj_struct/W2/G", "docs/otchety/harj_struct/W2", "docs/otchety/harj_x1", "models_v2/s18"):
        (t / dd).mkdir(parents=True)
    (t / "data/regen/harj_struct/R/rck.parquet").write_bytes(b"r")
    (t / "data/regen/harj_struct/W1/A/a.parquet").write_bytes(b"a")
    (t / "data/regen/harj_struct/W2/G/g.parquet").write_bytes(b"g")
    (t / "docs/otchety/harj_struct/W2/W2_SUMMARY.csv").write_text("v\n")
    (t / "docs/otchety/harj_x1/CHECKPOINT.json").write_text("{}")
    for m in ("r_walk", "w1_eval", "wg_core", "wk_free"):
        (t / "models_v2/s18" / (m + ".py")).write_text("x = 1\n")
    for a, v in (("ROOT", t), ("H", t / "data/regen"), ("DIRS", [t / "data/regen/harj_struct/R"]), ("FILES", [t / "docs/otchety/harj_x1/CHECKPOINT.json"]),
                 ("W2_DIRS", [t / "data/regen/harj_struct/W1", t / "docs/otchety/harj_struct/W1"]), ("W3_DIRS", [t / "data/regen/harj_struct/W2", t / "docs/otchety/harj_struct/W2"])):
        monkeypatch.setattr(G, a, v)
    return t


def test_snapshot_w3_guards_w2_results_and_modules_w2_does_not(guarded):
    names = {"w2_res": "data/regen/harj_struct/W2/G/g.parquet", "w2_doc": "docs/otchety/harj_struct/W2/W2_SUMMARY.csv", "w2_mod": "models_v2/s18/wg_core.py"}
    snaps = {}
    for w in ("W1", "W2", "W3"):
        G.WAVE[0] = w
        snaps[w] = set(G.snapshot())
    assert all(v not in snaps["W1"] and v not in snaps["W2"] and v in snaps["W3"] for v in names.values())
    assert "data/regen/harj_struct/W1/A/a.parquet" in snaps["W2"] and "data/regen/harj_struct/W1/A/a.parquet" in snaps["W3"] and "models_v2/s18/wk_free.py" not in snaps["W3"]
    G.WAVE[0] = "W3"
    s = G.snapshot()
    (guarded / "data/regen/harj_struct/W2/G/g.parquet").write_bytes(b"zz")
    assert G.compare(s, G.snapshot()) != []                      # изменение результата W2 в W3 — нарушение
    G.WAVE[0] = "W2"
    s = G.snapshot()
    (guarded / "data/regen/harj_struct/W2/G/g.parquet").write_bytes(b"yy")
    assert G.compare(s, G.snapshot()) == []                      # в W2 это рабочий каталог


@pytest.fixture
def q(tmp_path, monkeypatch):
    base = tmp_path / "W1"
    for a, v in (("BASE", base), ("LOG", base / "queue.log"), ("SLOTS", base / ".slots"), ("ROOT", tmp_path)):
        monkeypatch.setattr(Q, a, v)
    monkeypatch.setattr(Q, "refuse_reason", lambda path=None: "")
    return dict(cmd=[sys.executable, "-c", "pass"])      # команда очереди (не запуск тяжёлых расчётов)


@pytest.mark.parametrize("x", list("KLMN"))
def test_queue_klmn_only_with_wave_w3(q, x):
    assert Q.run(x, 1, 4, 0.0, q["cmd"]) == 3 and Q.run(x, 1, 4, 0.0, q["cmd"], "W1") == 3 and Q.run(x, 1, 4, 0.0, q["cmd"], "W2") == 3
    assert Q.run(x, 1, 4, 0.0, q["cmd"], "W3") == 0 and ("\t%s\t" % x) in Q.LOG.read_text(encoding="utf-8")


def test_queue_gj_refused_with_wave_w3_and_main_flag(q):
    assert Q.run("G", 1, 4, 0.0, q["cmd"], "W3") == 3
    assert Q.main(["run", "--team", "K", "--threads", "1", "--wave", "W3", "--"] + q["cmd"]) == 0
    assert Q.main(["run", "--team", "K", "--threads", "1", "--"] + q["cmd"]) == 3
    assert Q.main(["run", "--team", "G", "--threads", "1", "--wave", "W3", "--"] + q["cmd"]) == 3
