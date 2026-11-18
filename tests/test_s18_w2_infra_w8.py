"""W8-INFRA-T: волна W8 (команды S, T, U, V) в обобщённых `w1_reg` / `w1_guard` / `w1_queue` (таблица `WAVE_TEAMS`, `wave_cfg`): строка `W8-N:` на временном плане (только tmp_path), база — ключи `S.W7.*`,
ключи `S.W8.<X>.registered`, единый N для четырёх команд, rmax на команду и резерв на сумму `S.W8.*`, снимок guard W8 охраняет W1…W7 (в том числе модули `wq_`, `wr_`, не `ws_…wv_`).
Волна — глобальное состояние: фикстура возвращает W1 (№ 43/52). Подмены — monkeypatch; модули — боевые или копии из `W1_MUT_DIR`. Плана W8 в дереве ещё нет: условная строка и условные размеры — только в tmp_path.
Последний тест сверяет sha боевых CHECKPOINT / ALL_TRIALS и файлов docs W1…W7 с моментом импорта (W8 исключён: туда пишут команды)."""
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

LINE8 = "W8-N: base_n=1027 base_nw=3759 res=16 res_w=32 rmax=4"
N8, NW8 = 1027 + 16, 3759 + 32
ROOT = Path(__file__).resolve().parents[1]
TEAMS8 = list("STUV")


def _load(name):
    d = os.environ.get("W1_MUT_DIR")
    if d and (Path(d) / (name + ".py")).exists():
        spec = importlib.util.spec_from_file_location(name + "_w8t", Path(d) / (name + ".py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    return importlib.import_module("models_v2.s18." + name)


G, Q = _load("w1_guard"), _load("w1_queue")


def _real_state():
    fs = [Path(RG.CKPT), Path(RG.TRIALS)] + [p for w in range(1, 8) for p in sorted((ROOT / ("docs/otchety/harj_struct/W%d" % w)).rglob("*")) if p.is_file()]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in fs if p.exists()}


REAL0 = _real_state()


@pytest.fixture(autouse=True)
def _wave_isolation():
    assert RG.WAVE[0] == "W1" and G.WAVE[0] == "W1", "волна протекла из предыдущего теста (№ 43/52)"
    yield
    RG.use_wave("W1")
    G.WAVE[0] = "W1"


def plan(tmp, text=None):
    p = tmp / "W8_STAT_PLAN.md"
    p.write_text(LINE8 + "\n" if text is None else text, encoding="utf-8")
    return p


def world(tmp, extra=None, w7=True):
    w = w1world(tmp)
    base = {"S.W1.A.registered": dict(n=933, n_wide=3571, rows=1), "S.W6.Q.registered": dict(n=1026, n_wide=3757, rows=4), "plain": {"x": 1}}
    if w7:
        base["S.W7.R.registered"] = dict(n=1027, n_wide=3759, rows=1)      # база W8 — N волны W7
    w["ckpt"].write_text(dump({**base, **(extra or {})}), encoding="utf-8")
    return w


def team8(w, x, ids=None):
    kw = _team(w, x, ids)
    rewrite_reg(kw, lambda m: [r.update(role="main" if i == 0 else "ctrl") for i, r in enumerate(m["rows"])])
    return kw


def key8(kw, x):
    return json.loads(kw["ckpt"].read_text(encoding="utf-8"))["S.W8.%s.registered" % x]


def test_wave_cfg_and_table():
    W = RG.W2
    assert W.WAVE_TEAMS["W8"] == "STUV" and W.WAVE_TEAMS["W7"] == "R" and W.wave_cfg("W8")[0] == tuple("STUV")
    assert W.wave_cfg("W8")[3].name == "W8_STAT_PLAN.md" and W.wave_cfg("W8")[2].name == "W8" and W.wave_cfg("W8")[1].name == "W8"
    assert W.PREV["W8"] == "S.W7." and W.PREV["W7"] == "S.W6." and all(x in W.LATER_TEAMS for x in "RSTUV")


def test_known_answer_n_same_for_four_teams_key_and_plan_sha(tmp_path):
    p = plan(tmp_path)
    RG.use_wave("W8", p)
    assert RG.WAVE[0] == "W8" and RG.TEAMS == tuple("STUV") and all(RG.key_of(x) == "S.W8.%s.registered" % x for x in TEAMS8)
    w = world(tmp_path)
    kws = [team8(w, x, ["%s8_%d" % (x, i) for i in range(4)]) for x in TEAMS8]
    for kw in kws:
        assert reg(kw) == 4                                        # 4 + 4 + 4 + 4 = 16 = res
    for kw in kws:
        k = key8(kw, kw["team"])
        assert (k["n"], k["n_wide"], k["n_base"], k["n_wide_base"], k["rows"]) == (N8, NW8, 1027, 3759, 4) and k["plan_sha256"] == sha(p) and chk(kw) == []
    with pytest.raises(SystemExit):
        reg(team8(w, "S", ["S8_9"]))                            # ключ S уже есть, резерв исчерпан


@pytest.mark.parametrize("rows,used,ok", [(4, 0, True), (5, 0, False), (4, 2, True), (4, 3, False), (1, 5, True), (1, 6, False)])
def test_rmax_4_and_reserve_sum_over_all_s_w8(tmp_path, rows, used, ok):
    """Условный план res=6 res_w=12 rmax=4 (боевой res=16 при rmax=4 не отличал бы мутант «rmax не проверяется» от резерва): rmax и резерв проверяются независимо; резерв — по сумме всех S.W8.*."""
    RG.use_wave("W8", plan(tmp_path, "W8-N: base_n=1027 base_nw=3759 res=6 res_w=12 rmax=4\n"))
    extra = {"S.W8.T.registered": dict(n=1027 + 6, n_wide=3759 + 12, rows=used)} if used else None      # запись другой команды той же волны
    kw = team8(world(tmp_path, extra=extra), "S", ["S8_%d" % i for i in range(rows)])
    before = snap(kw)
    if ok:
        reg(kw)
        return
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


@pytest.mark.parametrize("name", ["no_w7_key", "w6_keys_only", "w7_key_n_1026", "w7_key_wide_wrong", "other_key_above_base"])
def test_base_of_w8_is_s_w7_keys(tmp_path, name):
    RG.use_wave("W8", plan(tmp_path))
    w = world(tmp_path, w7=name not in ("no_w7_key", "w6_keys_only"))
    cp = json.loads(w["ckpt"].read_text(encoding="utf-8"))
    if name == "w6_keys_only":      # ключ W6 с N = базе W8: при базе «не из S.W7.*» (мутант) регистрация прошла бы
        cp["S.W6.Q.registered"] = dict(n=1027, n_wide=3759, rows=4)
    cp.update({"w7_key_n_1026": {"S.W7.R.registered": dict(n=1026, n_wide=3759, rows=1)}, "w7_key_wide_wrong": {"S.W7.R.registered": dict(n=1027, n_wide=3757, rows=1)},
               "other_key_above_base": {"S.AA.registered": dict(n=1100, n_wide=3000)}}.get(name, {}))
    w["ckpt"].write_text(dump(cp), encoding="utf-8")
    kw = team8(w, "U", ["U8_0"])
    before = snap(kw)
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


@pytest.mark.parametrize("text", [None, "# нет\n", "W7-N: base_n=1027 base_nw=3759 res=16 res_w=32 rmax=4\n", "W8-N: base_n=1027 base_nw=3759 res=16 res_w=32\n",
                                  "W8-N: base_n=1027 base_nw=3759 res=3 res_w=6 rmax=4\n", "W8-N: base_n=1027 base_nw=3759 res=16 res_w=32 rmax=0\n"])
def test_w8_plan_without_valid_line_refuses_and_wave_stays(tmp_path, text):
    p = tmp_path / "W8_STAT_PLAN.md"            # None — плана нет; rmax=4 при res=3 — rmax > res; rmax=0; W7-N — чужая метка волны
    if text is not None:
        p.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit):
        RG.use_wave("W8", p)
    assert RG.WAVE[0] == "W1" and RG.TEAMS == tuple("ABCDEF")


def test_teams_by_wave_in_registrar(tmp_path):
    w = world(tmp_path)
    s, r = team8(w, "S", ["S8_0"]), team8(w, "R", ["R8_0"])
    with pytest.raises(SystemExit):
        reg(s)                                                     # W1: S не принимается
    RG.use_wave("W8", plan(tmp_path))
    with pytest.raises(SystemExit):
        reg(r)                                                     # W8: R (W7) не принимается
    p7 = tmp_path / "W7_STAT_PLAN.md"
    p7.write_text("W7-N: base_n=1026 base_nw=3757 res=1 res_w=2 rmax=1\n", encoding="utf-8")
    RG.use_wave("W7", p7)
    with pytest.raises(SystemExit):
        reg(s)                                                     # W7: S не принимается


# ---- guard / queue ----
@pytest.mark.parametrize("x", TEAMS8)
def test_guard_team_stuv_only_with_wave_w8(x, capsys):
    rc = G.main(["--wave", "W8", "--team", x])
    out = capsys.readouterr().out
    assert rc in (0, 1) and out.startswith("team %s:" % x) and "∉" not in out
    for wave in ("W1", "W7"):
        assert G.main(["--wave", wave, "--team", x]) == 1 and "∉" in capsys.readouterr().out


@pytest.mark.parametrize("x", list("ABCDEFGHIJKLMNOPQR"))
def test_guard_other_waves_teams_refused_in_w8(x, capsys):
    assert G.main(["--wave", "W8", "--team", x]) == 1 and "∉ S…V" in capsys.readouterr().out
    assert G.main(["--wave", "W15"]) == 2


def test_guard_scan_w8_paths_and_foreign_imports(tmp_path):
    d = tmp_path / "models_v2/s18"
    d.mkdir(parents=True)

    def scan(body, x="S"):
        (d / ("w%s_m.py" % x.lower())).write_text("from pathlib import Path\n" + body, encoding="utf-8")
        return G.team_scan(x, root=tmp_path)
    assert scan('def f(df):\n    df.to_parquet("data/regen/harj_struct/W8/S/x.parquet")\n') == []
    for body in ('def f(df):\n    df.to_parquet("data/regen/harj_struct/W8/T/x.parquet")\n', 'def f(df):\n    df.to_parquet("data/regen/harj_struct/W7/R/x.parquet")\n',
                 "from models_v2.s18 import wt_core\n", "from models_v2.s18 import wv_core\n"):
        assert scan(body), body
    assert scan("from models_v2.s18 import ws_core\nfrom models_v2.s18 import wr_core\nfrom models_v2.s18 import wq_core\nfrom models_v2.s18 import w1_eval\n") == []      # свои и прежних волн — можно
    assert scan("from models_v2.s18 import wu_core\n", "V") and scan("from models_v2.s18 import wv_core\n", "V") == []
    assert scan('def f(df):\n    df.to_parquet("data/regen/harj_struct/W8/V/x.parquet")\n', "V") == []


@pytest.fixture
def guarded(tmp_path, monkeypatch):
    t = tmp_path
    for w in ("W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8"):
        (t / "data/regen/harj_struct" / w / "x").mkdir(parents=True)
        (t / "data/regen/harj_struct" / w / "x" / "r.parquet").write_bytes(w.encode())
        (t / "docs/otchety/harj_struct" / w).mkdir(parents=True)
        (t / "docs/otchety/harj_struct" / w / "SUMMARY.csv").write_text(w)
    (t / "models_v2/s18").mkdir(parents=True)
    for m in ("w1_eval", "wa_core", "wo_core", "wp_core", "wq_core", "wr_core", "ws_free", "wt_free", "wu_free", "wv_free"):
        (t / "models_v2/s18" / (m + ".py")).write_text("x = 1\n")
    for a, v in (("ROOT", t), ("H", t / "data/regen"), ("DIRS", []), ("FILES", [])):
        monkeypatch.setattr(G, a, v)
    return t


def _check_w8(s):
    res = lambda w: "data/regen/harj_struct/%s/x/r.parquet" % w
    doc = lambda w: "docs/otchety/harj_struct/%s/SUMMARY.csv" % w
    assert all(res(w) in s and doc(w) in s for w in ("W1", "W2", "W3", "W4", "W5", "W6", "W7")) and res("W8") not in s and doc("W8") not in s
    assert "models_v2/s18/wq_core.py" in s and "models_v2/s18/wr_core.py" in s and "models_v2/s18/wp_core.py" in s
    assert not any("models_v2/s18/w%s_free.py" % x in s for x in "stuv")


def test_snapshot_w8_guards_w1_to_w7_incl_wr_modules_but_not_own_wave(guarded):
    G.WAVE[0] = "W8"
    _check_w8(set(G.snapshot()))


def test_mutation_earlier_le_instead_of_lt_is_caught(guarded, monkeypatch):
    def earlier_le(wave):
        k = int(wave[1:])
        ws = ["W1"] + [w for w in G.WAVE_TEAMS if int(w[1:]) <= k]       # мутант: `<` → `<=`
        mods = tuple(p for w in ws for p in (G.W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in G.WAVE_TEAMS[w])))
        return [d for w in ws for d in (G.H / "harj_struct" / w, G.ROOT / "docs/otchety/harj_struct" / w)], mods
    monkeypatch.setattr(G, "_earlier", earlier_le)
    G.WAVE[0] = "W8"
    with pytest.raises(AssertionError):
        _check_w8(set(G.snapshot()))


@pytest.mark.parametrize("what", ["1", "2", "3", "4", "5", "6", "7"])
def test_compare_w8_catches_changes_in_w1_to_w7_but_not_own_dir(guarded, what):
    G.WAVE[0] = "W8"
    s = G.snapshot()
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what)).write_bytes(b"zz")
    assert G.compare(s, G.snapshot()) != []
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what)).write_bytes(("W" + what).encode())
    (guarded / "data/regen/harj_struct/W8/x/r.parquet").write_bytes(b"own")
    assert G.compare(s, G.snapshot()) == []


@pytest.mark.parametrize("mod,caught", [("wq_core", True), ("wr_core", True), ("ws_free", False), ("wv_free", False)])
def test_compare_w8_catches_change_in_wq_wr_modules_not_ws_wv(guarded, mod, caught):
    G.WAVE[0] = "W8"
    s = G.snapshot()
    (guarded / "models_v2/s18" / (mod + ".py")).write_text("x = 2\n")
    assert bool(G.compare(s, G.snapshot())) is caught


@pytest.fixture
def q(tmp_path, monkeypatch):
    base = tmp_path / "W1"
    for a, v in (("BASE", base), ("LOG", base / "queue.log"), ("SLOTS", base / ".slots"), ("ROOT", tmp_path)):
        monkeypatch.setattr(Q, a, v)
    monkeypatch.setattr(Q, "refuse_reason", lambda path=None: "")
    return dict(cmd=[sys.executable, "-c", "pass"])


@pytest.mark.parametrize("x", TEAMS8)
def test_queue_stuv_only_with_wave_w8(q, x):
    assert all(Q.run(x, 1, 4, 0.0, q["cmd"], w) == 3 for w in ("W1", "W2", "W7", "W9"))
    assert Q.run(x, 1, 4, 0.0, q["cmd"], "W8") == 0 and ("\t%s\t" % x) in Q.LOG.read_text(encoding="utf-8")
    assert Q.main(["run", "--team", x, "--threads", "1", "--wave", "W8", "--"] + q["cmd"]) == 0
    assert Q.main(["run", "--team", x, "--threads", "1", "--"] + q["cmd"]) == 3


def test_queue_r_and_q_refused_in_w8_and_s_refused_in_w7(q):
    assert Q.run("R", 1, 4, 0.0, q["cmd"], "W8") == 3 and Q.run("Q", 1, 4, 0.0, q["cmd"], "W8") == 3
    assert Q.run("R", 1, 4, 0.0, q["cmd"], "W7") == 0 and Q.run("Q", 1, 4, 0.0, q["cmd"], "W6") == 0


def test_a_frozen_allows_w8_line_in_current_file():
    import test_s18_wq_ver as V
    raw = (V.ROOT / V.W2).read_text(encoding="utf-8")
    assert '"W8": "STUV"' in raw      # строка волны на месте (иначе тест слеп); допуск — правило a_frozen из W7
    V.a_frozen(texts={V.W2: raw.encode("utf-8")})


def test_zz_real_files_untouched_by_this_module():
    assert _real_state() == REAL0
