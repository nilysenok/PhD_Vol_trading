"""W5-INFRA-T: волна W5 (команда P) в обобщённых `w1_reg` / `w1_guard` / `w1_queue` (таблица `WAVE_TEAMS`, `wave_cfg`): строка `W5-N:` на временном плане, база — ключи `S.W4.*`, ключ `S.W5.P.registered`,
снимок guard W5 охраняет W1…W4 (в том числе модули `wo_`). Волна — глобальное состояние: фикстура возвращает W1 (№ 43/52). Только копии в tmp_path; подмены — monkeypatch. Модули — боевые или копии из `W1_MUT_DIR`.
Последний тест сверяет sha боевых CHECKPOINT / ALL_TRIALS и файлов docs/W1…W5 с моментом импорта (боевое не тронуто)."""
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

LINE5 = "W5-N: base_n=1017 base_nw=3739 res=6 res_w=12 rmax=6"
N5, NW5 = 1017 + 6, 3739 + 12
ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    d = os.environ.get("W1_MUT_DIR")
    if d and (Path(d) / (name + ".py")).exists():
        spec = importlib.util.spec_from_file_location(name + "_w5t", Path(d) / (name + ".py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    return importlib.import_module("models_v2.s18." + name)


G, Q = _load("w1_guard"), _load("w1_queue")


def _real_state():
    fs = [Path(RG.CKPT), Path(RG.TRIALS)] + [p for w in range(1, 5) for p in sorted((ROOT / ("docs/otchety/harj_struct/W%d" % w)).rglob("*")) if p.is_file()]
    fs += sorted(p for p in (ROOT / "docs/otchety/harj_struct/W5").glob("W5_*") if p.is_file())      # W5/P/ пишет команда P параллельно — не охраняется; план W5 — да
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in fs if p.exists()}


REAL0 = _real_state()


@pytest.fixture(autouse=True)
def _wave_isolation():
    assert RG.WAVE[0] == "W1" and G.WAVE[0] == "W1", "волна протекла из предыдущего теста (№ 43/52)"
    yield
    RG.use_wave("W1")
    G.WAVE[0] = "W1"


def plan(tmp, text=None):
    p = tmp / "W5_STAT_PLAN.md"
    p.write_text(LINE5 + "\n" if text is None else text, encoding="utf-8")
    return p


def world(tmp, extra=None, w4=True):
    w = w1world(tmp)
    base = {"S.W1.A.registered": dict(n=933, n_wide=3571, rows=1), "S.W2.G.registered": dict(n=981, n_wide=3667, rows=3),
            "S.W3.K.registered": dict(n=1005, n_wide=3715, rows=3), "plain": {"x": 1}}
    if w4:
        base["S.W4.O.registered"] = dict(n=1017, n_wide=3739, rows=3)      # база W5 — N волны W4
    w["ckpt"].write_text(dump({**base, **(extra or {})}), encoding="utf-8")
    return w


def team_p(w, ids=None):
    kw = _team(w, "P", ids)
    rewrite_reg(kw, lambda m: [r.update(role="main" if i == 0 else "ctrl") for i, r in enumerate(m["rows"])])
    return kw


def k5(kw):
    return json.loads(kw["ckpt"].read_text(encoding="utf-8"))["S.W5.P.registered"]


def test_wave_cfg_and_table():
    W = RG.W2                                                   # боевой модуль или копия мутанта
    assert W.WAVE_TEAMS["W5"] == "P" and W.WAVE_TEAMS["W4"] == "O" and W.wave_cfg("W5")[0] == ("P",)
    assert W.wave_cfg("W5")[3].name == "W5_STAT_PLAN.md" and W.wave_cfg("W5")[2].name == "W5" and W.wave_cfg("W5")[1].name == "W5"
    assert W.PREV["W5"] == "S.W4." and W.PREV["W4"] == "S.W3." and "P" in W.LATER_TEAMS and "O" in W.LATER_TEAMS


def test_known_answer_n_from_w5_line_key_and_plan_sha(tmp_path):
    p = plan(tmp_path)
    RG.use_wave("W5", p)
    assert RG.WAVE[0] == "W5" and RG.TEAMS == ("P",) and RG.key_of("P") == "S.W5.P.registered"
    kw = team_p(world(tmp_path))
    assert reg(kw) == 3
    k = k5(kw)
    assert (k["n"], k["n_wide"], k["n_base"], k["n_wide_base"], k["rows"]) == (N5, NW5, 1017, 3739, 3) and k["plan_sha256"] == sha(p) and chk(kw) == []


@pytest.mark.parametrize("rows,used,ok", [(6, 0, True), (7, 0, False), (3, 3, True), (4, 3, False), (1, 5, True), (1, 6, False)])
def test_rmax_6_and_reserve_6_sum_over_all_s_w5(tmp_path, rows, used, ok):
    RG.use_wave("W5", plan(tmp_path))
    kw = team_p(world(tmp_path, extra={"S.W5.O.registered": dict(n=N5, n_wide=NW5, rows=used)} if used else None), ["P%d" % i for i in range(rows)])
    before = snap(kw)
    if ok:
        reg(kw)
        return
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


@pytest.mark.parametrize("rows,ok", [(6, True), (7, False)])
def test_rmax_refused_independently_of_reserve(tmp_path, rows, ok):
    RG.use_wave("W5", plan(tmp_path, "W5-N: base_n=1017 base_nw=3739 res=12 res_w=24 rmax=6\n"))      # res 12 > rmax 6: 7 строк проходят резерв, режет только rmax
    kw = team_p(world(tmp_path), ["P%d" % i for i in range(rows)])
    before = snap(kw)
    if ok:
        assert reg(kw) == rows
        return
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


@pytest.mark.parametrize("name", ["no_w4_key", "w3_keys_only", "w4_key_n_1016", "w4_key_wide_wrong", "other_key_above_base"])
def test_base_of_w5_is_s_w4_keys(tmp_path, name):
    RG.use_wave("W5", plan(tmp_path))
    w = world(tmp_path, w4=name not in ("no_w4_key", "w3_keys_only"))
    cp = json.loads(w["ckpt"].read_text(encoding="utf-8"))
    cp.update({"w4_key_n_1016": {"S.W4.O.registered": dict(n=1016, n_wide=3739, rows=3)}, "w4_key_wide_wrong": {"S.W4.O.registered": dict(n=1017, n_wide=3715, rows=3)},
               "other_key_above_base": {"S.AA.registered": dict(n=1100, n_wide=3000)}}.get(name, {}))
    w["ckpt"].write_text(dump(cp), encoding="utf-8")
    kw = team_p(w)
    before = snap(kw)
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


@pytest.mark.parametrize("text", [None, "# нет\n", "W4-N: base_n=1017 base_nw=3739 res=6 res_w=12 rmax=6\n", "W5-N: base_n=1017 base_nw=3739 res=6 res_w=12\n",
                                  "W5-N: base_n=1017 base_nw=3739 res=4 res_w=8 rmax=6\n", "W5-N: base_n=1017 base_nw=3739 res=6 res_w=12 rmax=0\n"])
def test_w5_plan_without_valid_line_refuses_and_wave_stays(tmp_path, text):
    p = tmp_path / "W5_STAT_PLAN.md"            # None — файла плана нет; res=4 при rmax=6 — rmax > res; rmax=0 — не ≥ 1; W4-N — чужая метка волны
    if text is not None:
        p.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit):
        RG.use_wave("W5", p)
    assert RG.WAVE[0] == "W1" and RG.TEAMS == tuple("ABCDEF")


def test_team_p_refused_in_other_waves_and_other_teams_in_w5(tmp_path):
    w = world(tmp_path)
    p, o = team_p(w), _team(w, "O")
    with pytest.raises(SystemExit):
        reg(p)                                                  # W1: P не принимается
    RG.use_wave("W5", plan(tmp_path))
    with pytest.raises(SystemExit):
        reg(o)                                                  # W5: O не принимается


def test_w1_restored_after_w5(tmp_path):
    RG.use_wave("W5", plan(tmp_path))
    RG.use_wave("W1")
    assert RG.TEAMS == tuple("ABCDEF") and (RG.W1_RES, RG.W1_RMAX, RG.W1_BASE_N) == (48, 8, 885) and RG.WAVE[0] == "W1" and RG.DOCS.name == "W1"


# ---- guard / queue ----
def test_guard_team_p_only_with_wave_w5(capsys):
    rc = G.main(["--wave", "W5", "--team", "P"])
    out = capsys.readouterr().out
    assert rc in (0, 1) and out.startswith("team P:") and "∉" not in out
    for wave in ("W1", "W2", "W3", "W4"):
        assert G.main(["--wave", wave, "--team", "P"]) == 1 and "∉" in capsys.readouterr().out
    for x in "AGKO":
        assert G.main(["--wave", "W5", "--team", x]) == 1 and "∉ P" in capsys.readouterr().out
    assert G.main(["--wave", "W15", "--team", "P"]) == 2


def test_guard_scan_w5_paths_and_imports(tmp_path):
    d = tmp_path / "models_v2/s18"
    d.mkdir(parents=True)

    def scan(body, x="P"):
        (d / ("w%s_m.py" % x.lower())).write_text("from pathlib import Path\n" + body, encoding="utf-8")
        return G.team_scan(x, root=tmp_path)
    assert scan('def f(df):\n    df.to_parquet("data/regen/harj_struct/W5/P/x.parquet")\n') == []
    for body in ('def f(df):\n    df.to_parquet("data/regen/harj_struct/W4/O/x.parquet")\n', 'def f(df):\n    df.to_parquet("data/regen/harj_struct/W5/Q/x.parquet")\n'):
        assert scan(body) != [], body                            # чужой каталог — нарушение
    assert scan("from models_v2.s18 import wo_core\nfrom models_v2.s18 import wk_core\nfrom models_v2.s18 import wp_core\n") == []      # модули предыдущих волн и свои — можно


def test_guard_foreign_import_filter_for_w5_team_via_patched_table(tmp_path, monkeypatch):
    """Единственная команда волны не может импортировать «чужую» wp_; при двух командах (подмена таблицы в процессе) фильтр w<x>_ работает для P и Q."""
    monkeypatch.setitem(G.WAVE_TEAMS, "W5", "PQ")
    d = tmp_path / "models_v2/s18"
    d.mkdir(parents=True)
    (d / "wp_m.py").write_text("from models_v2.s18 import wq_core\n", encoding="utf-8")
    (d / "wq_m.py").write_text("from models_v2.s18 import wp_core\n", encoding="utf-8")
    assert any("импорт модуля другой команды" in b for b in G.team_scan("P", root=tmp_path))
    assert any("импорт модуля другой команды" in b for b in G.team_scan("Q", root=tmp_path))
    (d / "wp_m.py").write_text("from models_v2.s18 import wo_core\nfrom models_v2.s18 import wp_core\n", encoding="utf-8")
    assert G.team_scan("P", root=tmp_path) == []


@pytest.fixture
def guarded(tmp_path, monkeypatch):
    t = tmp_path
    for w in ("W1", "W2", "W3", "W4", "W5"):
        (t / "data/regen/harj_struct" / w / "x").mkdir(parents=True)
        (t / "data/regen/harj_struct" / w / "x" / "r.parquet").write_bytes(w.encode())
        (t / "docs/otchety/harj_struct" / w).mkdir(parents=True)
        (t / "docs/otchety/harj_struct" / w / "SUMMARY.csv").write_text(w)
    (t / "data/regen/harj_struct/R").mkdir(parents=True)
    (t / "docs/otchety/harj_x1").mkdir(parents=True)
    (t / "models_v2/s18").mkdir(parents=True)
    (t / "data/regen/harj_struct/R/rck.parquet").write_bytes(b"r")
    (t / "docs/otchety/harj_x1/CHECKPOINT.json").write_text("{}")
    for m in ("r_walk", "w1_eval", "wa_core", "wg_core", "wk_core", "wo_core", "wp_free"):
        (t / "models_v2/s18" / (m + ".py")).write_text("x = 1\n")
    for a, v in (("ROOT", t), ("H", t / "data/regen"), ("DIRS", [t / "data/regen/harj_struct/R"]), ("FILES", [t / "docs/otchety/harj_x1/CHECKPOINT.json"])):
        monkeypatch.setattr(G, a, v)
    return t


def _check_snapshots(snaps):
    res = lambda w: "data/regen/harj_struct/%s/x/r.parquet" % w
    doc = lambda w: "docs/otchety/harj_struct/%s/SUMMARY.csv" % w
    assert all(res(w) in snaps["W5"] and doc(w) in snaps["W5"] for w in ("W1", "W2", "W3", "W4")) and res("W5") not in snaps["W5"] and doc("W5") not in snaps["W5"]
    assert res("W4") not in snaps["W4"] and res("W3") in snaps["W4"]
    assert {"models_v2/s18/w1_eval.py", "models_v2/s18/wa_core.py", "models_v2/s18/wg_core.py", "models_v2/s18/wk_core.py", "models_v2/s18/wo_core.py"} <= snaps["W5"]      # wo_ охраняется в W5
    assert "models_v2/s18/wp_free.py" not in snaps["W5"] and "models_v2/s18/wo_core.py" not in snaps["W4"]                                                             # wp_ — свой, wo_ в W4 — свой


def _snaps(G_):
    out = {}
    for w in ("W1", "W2", "W3", "W4", "W5"):
        G_.WAVE[0] = w
        out[w] = set(G_.snapshot())
    return out


def test_snapshot_w5_guards_w1_to_w4_incl_wo_modules_but_not_own_wave(guarded):
    _check_snapshots(_snaps(G))


def test_mutation_earlier_le_instead_of_lt_is_caught(guarded, monkeypatch):
    def earlier_le(wave):
        k = int(wave[1:])
        ws = ["W1"] + [w for w in G.WAVE_TEAMS if int(w[1:]) <= k]       # мутант: `<` → `<=`
        mods = tuple(p for w in ws for p in (G.W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in G.WAVE_TEAMS[w])))
        return [d for w in ws for d in (G.H / "harj_struct" / w, G.ROOT / "docs/otchety/harj_struct" / w)], mods
    monkeypatch.setattr(G, "_earlier", earlier_le)
    with pytest.raises(AssertionError):
        _check_snapshots(_snaps(G))


@pytest.mark.parametrize("what", ["1", "2", "3", "4"])
def test_compare_w5_catches_changes_in_w1_to_w4_results_but_not_own_dir(guarded, what):
    G.WAVE[0] = "W5"
    s = G.snapshot()
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what)).write_bytes(b"zz")
    assert G.compare(s, G.snapshot()) != []
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what)).write_bytes(("W" + what).encode())
    (guarded / "data/regen/harj_struct/W5/x/r.parquet").write_bytes(b"own")
    assert G.compare(s, G.snapshot()) == []                     # свои выходы W5 — рабочие


def test_compare_w5_catches_change_in_wo_module(guarded):
    G.WAVE[0] = "W5"
    s = G.snapshot()
    (guarded / "models_v2/s18/wo_core.py").write_text("x = 2\n")
    assert any("wo_core" in b for b in G.compare(s, G.snapshot()))


@pytest.fixture
def q(tmp_path, monkeypatch):
    base = tmp_path / "W1"
    for a, v in (("BASE", base), ("LOG", base / "queue.log"), ("SLOTS", base / ".slots"), ("ROOT", tmp_path)):
        monkeypatch.setattr(Q, a, v)
    monkeypatch.setattr(Q, "refuse_reason", lambda path=None: "")
    return dict(cmd=[sys.executable, "-c", "pass"])


def test_queue_p_only_with_wave_w5_and_o_refused_in_w5(q):
    assert all(Q.run("P", 1, 4, 0.0, q["cmd"], w) == 3 for w in ("W1", "W2", "W3", "W4", "W9"))      # (P, W4) — отказ
    assert Q.run("P", 1, 4, 0.0, q["cmd"]) == 3
    assert Q.run("P", 1, 4, 0.0, q["cmd"], "W5") == 0 and "\tP\t" in Q.LOG.read_text(encoding="utf-8")
    assert all(Q.run(x, 1, 4, 0.0, q["cmd"], "W5") == 3 for x in "OGK")                           # (O, W5) — отказ
    assert Q.main(["run", "--team", "P", "--threads", "1", "--wave", "W5", "--"] + q["cmd"]) == 0
    assert Q.main(["run", "--team", "P", "--threads", "1", "--"] + q["cmd"]) == 3
    assert Q.main(["run", "--team", "O", "--threads", "1", "--wave", "W5", "--"] + q["cmd"]) == 3


def test_zz_real_files_untouched_by_this_module():
    assert _real_state() == REAL0                               # боевые CHECKPOINT.json, ALL_TRIALS.csv и docs W1…W4 и план W5 — как при импорте
