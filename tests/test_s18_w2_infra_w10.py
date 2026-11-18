"""W10-INFRA-T: волна W10 (команда Y; Z по вердикту эквивалентности не считается) в обобщённых `w1_reg` / `w1_guard` / `w1_queue` (таблица `WAVE_TEAMS`, `wave_cfg`): строка `W10-N:` на временном плане (только tmp_path),
база — ключи `S.W9.*` (`S.W9.X.registered`: 1040 / 3785), ключ `S.W10.Y.registered`, rmax и резерв по сумме `S.W10.*`, снимок guard W10 охраняет W1…W9 (в том числе модули `wq_`…`wv_`, `wx_`, не `wy_`).
Волна — глобальное состояние: фикстура возвращает W1 (№ 43/52). Подмены — monkeypatch; модули — боевые или копии из `W1_MUT_DIR`. Плана W10 в дереве ещё нет: условная строка и размеры — только в tmp_path.
Последний тест сверяет sha боевых CHECKPOINT / ALL_TRIALS и файлов docs W1…W9 с моментом импорта (W10 исключён: туда пишет команда)."""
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

LINE10 = "W10-N: base_n=1040 base_nw=3785 res=4 res_w=8 rmax=2"
N10, NW10 = 1040 + 4, 3785 + 8
ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    d = os.environ.get("W1_MUT_DIR")
    if d and (Path(d) / (name + ".py")).exists():
        spec = importlib.util.spec_from_file_location(name + "_w10t", Path(d) / (name + ".py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    return importlib.import_module("models_v2.s18." + name)


G, Q = _load("w1_guard"), _load("w1_queue")


def _real_state():
    fs = [Path(RG.CKPT), Path(RG.TRIALS)] + [p for w in range(1, 10) for p in sorted((ROOT / ("docs/otchety/harj_struct/W%d" % w)).rglob("*")) if p.is_file()]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in fs if p.exists()}


REAL0 = _real_state()


@pytest.fixture(autouse=True)
def _wave_isolation():
    assert RG.WAVE[0] == "W1" and G.WAVE[0] == "W1", "волна протекла из предыдущего теста (№ 43/52)"
    yield
    RG.use_wave("W1")
    G.WAVE[0] = "W1"


def plan(tmp, text=None):
    p = tmp / "W10_STAT_PLAN.md"
    p.write_text(LINE10 + "\n" if text is None else text, encoding="utf-8")
    return p


def world(tmp, extra=None, w9=True):
    w = w1world(tmp)
    base = {"S.W1.A.registered": dict(n=933, n_wide=3571, rows=1), "S.W7.R.registered": dict(n=1027, n_wide=3759, rows=1),
            "S.W8.S.registered": dict(n=1038, n_wide=3781, rows=4), "S.W8.U.registered": dict(n=1038, n_wide=3781, rows=3), "plain": {"x": 1}}
    if w9:
        base["S.W9.X.registered"] = dict(n=1040, n_wide=3785, rows=2)      # база W10 — N волны W9
    w["ckpt"].write_text(dump({**base, **(extra or {})}), encoding="utf-8")
    return w


def team_y(w, ids=None):
    kw = _team(w, "Y", ids)
    rewrite_reg(kw, lambda m: [r.update(role="main" if i == 0 else "ctrl") for i, r in enumerate(m["rows"])])
    return kw


def test_wave_cfg_and_table():
    W = RG.W2
    assert W.WAVE_TEAMS["W10"] == "Y" and W.WAVE_TEAMS["W9"] == "X" and W.wave_cfg("W10")[0] == ("Y",)
    assert W.wave_cfg("W10")[3].name == "W10_STAT_PLAN.md" and W.wave_cfg("W10")[2].name == "W10" and W.wave_cfg("W10")[1].name == "W10"
    assert W.PREV["W10"] == "S.W9." and W.PREV["W9"] == "S.W8." and "Y" in W.LATER_TEAMS and all(x in W.LATER_TEAMS for x in "STUVX")


def test_known_answer_n_from_w10_line_key_and_plan_sha(tmp_path):
    p = plan(tmp_path)
    RG.use_wave("W10", p)
    assert RG.WAVE[0] == "W10" and RG.TEAMS == ("Y",) and RG.key_of("Y") == "S.W10.Y.registered"
    kw = team_y(world(tmp_path), ["Y0"])
    assert reg(kw) == 1
    k = json.loads(kw["ckpt"].read_text(encoding="utf-8"))["S.W10.Y.registered"]
    assert (k["n"], k["n_wide"], k["n_base"], k["n_wide_base"], k["rows"]) == (N10, NW10, 1040, 3785, 1) and k["plan_sha256"] == sha(p) and chk(kw) == []


def test_draft_manifest_y1_y1l_y1e_roles_registered_and_n_is_base_plus_res(tmp_path):
    """Черновик ролей команды Y: main W10-Y1, abl W10-Y1l (kind retrain), ctrl W10-Y1e (vs [W10-Y1]) — три строки (≤ rmax 2 + 1?): rmax=3 в условном плане."""
    RG.use_wave("W10", plan(tmp_path, "W10-N: base_n=1040 base_nw=3785 res=4 res_w=8 rmax=3\n"))
    kw = _team(world(tmp_path), "Y", ["W10-Y1", "W10-Y1l", "W10-Y1e"])
    rewrite_reg(kw, lambda m: [r.update(role=ro, **ex) for r, (ro, ex) in zip(m["rows"], (("main", {}), ("abl", {"kind": "retrain"}), ("ctrl", {"vs": ["W10-Y1"]})))])
    assert reg(kw) == 3
    k = json.loads(kw["ckpt"].read_text(encoding="utf-8"))["S.W10.Y.registered"]
    assert (k["n"], k["n_wide"], k["rows"]) == (N10 + 0, NW10 + 0, 3) and chk(kw) == []


@pytest.mark.parametrize("rows,used,ok", [(2, 0, True), (3, 0, False), (2, 2, True), (1, 3, True), (2, 3, False), (1, 4, False)])
def test_rmax_2_and_reserve_4_sum_over_all_s_w10(tmp_path, rows, used, ok):
    """Условный план res=4 при rmax=2: rmax и резерв проверяются независимо; резерв — по сумме всех S.W10.* (чужая запись той же волны)."""
    RG.use_wave("W10", plan(tmp_path))
    extra = {"S.W10.Z.registered": dict(n=N10, n_wide=NW10, rows=used)} if used else None
    kw = team_y(world(tmp_path, extra=extra), ["Y%d" % i for i in range(rows)])
    before = snap(kw)
    if ok:
        reg(kw)
        return
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


@pytest.mark.parametrize("name", ["no_w9_key", "w8_keys_only", "w9_key_n_1038", "w9_key_wide_wrong", "other_key_above_base"])
def test_base_of_w10_is_s_w9_keys(tmp_path, name):
    RG.use_wave("W10", plan(tmp_path))
    w = world(tmp_path, w9=name != "no_w9_key")
    cp = json.loads(w["ckpt"].read_text(encoding="utf-8"))
    if name == "w8_keys_only":      # ключ W8 с N = базе W10: при базе «не из S.W9.*» (мутант) регистрация прошла бы
        cp.pop("S.W9.X.registered")
        cp["S.W8.S.registered"] = dict(n=1040, n_wide=3785, rows=4)
        cp["S.W8.U.registered"] = dict(n=1040, n_wide=3785, rows=3)      # все ключи S.W8.* = базе W10: мутант «база из S.W8.*» принял бы, честная — нет ключей S.W9.*
    cp.update({"w9_key_n_1038": {"S.W9.X.registered": dict(n=1038, n_wide=3785, rows=2)}, "w9_key_wide_wrong": {"S.W9.X.registered": dict(n=1040, n_wide=3781, rows=2)},
               "other_key_above_base": {"S.AA.registered": dict(n=1100, n_wide=3000)}}.get(name, {}))
    w["ckpt"].write_text(dump(cp), encoding="utf-8")
    kw = team_y(w, ["Y0"])
    before = snap(kw)
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


@pytest.mark.parametrize("text", [None, "# нет\n", "W9-N: base_n=1040 base_nw=3785 res=4 res_w=8 rmax=2\n", "W10-N: base_n=1040 base_nw=3785 res=4 res_w=8\n",
                                  "W10-N: base_n=1040 base_nw=3785 res=1 res_w=2 rmax=2\n", "W10-N: base_n=1040 base_nw=3785 res=4 res_w=8 rmax=0\n"])
def test_w10_plan_without_valid_line_refuses_and_wave_stays(tmp_path, text):
    p = tmp_path / "W10_STAT_PLAN.md"            # None — плана нет; rmax=2 при res=1 — rmax > res; rmax=0; W9-N — чужая метка волны
    if text is not None:
        p.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit):
        RG.use_wave("W10", p)
    assert RG.WAVE[0] == "W1" and RG.TEAMS == tuple("ABCDEF")


def test_unknown_wave_w12_refused(tmp_path):
    with pytest.raises(SystemExit):
        RG.use_wave("W15", plan(tmp_path, LINE10 + "\nW15-N: base_n=1040 base_nw=3785 res=4 res_w=8 rmax=2\n"))
    assert RG.WAVE[0] == "W1"


def test_team_y_refused_in_other_waves_and_other_teams_in_w10(tmp_path):
    w = world(tmp_path)
    y = team_y(w, ["Y0"])
    for other in "XZ":            # X — команда W9, Z — команда не подключена (по вердикту эквивалентности не считается)
        o = _team(w, other, [other + "0"])
        rewrite_reg(o, lambda m: [r.update(role="main") for r in m["rows"]])      # у чужой команды корректный манифест: отказ — только из-за команды, не из-за ролей
        RG.use_wave("W10", plan(tmp_path))
        with pytest.raises(SystemExit):
            reg(o)
        RG.use_wave("W1")
    with pytest.raises(SystemExit):
        reg(y)                                                     # W1: Y не принимается
    for wave, line in (("W9", "W9-N: base_n=1038 base_nw=3781 res=4 res_w=8 rmax=2\n"), ("W8", "W8-N: base_n=1027 base_nw=3759 res=16 res_w=32 rmax=4\n")):
        p = tmp_path / ("%s_STAT_PLAN.md" % wave)
        p.write_text(line, encoding="utf-8")
        RG.use_wave(wave, p)
        with pytest.raises(SystemExit):
            reg(y)                                                 # W9, W8: Y не принимается
        RG.use_wave("W1")


@pytest.fixture
def guarded(tmp_path, monkeypatch):
    t = tmp_path
    for w in ("W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8", "W9", "W10"):
        (t / "data/regen/harj_struct" / w / "x").mkdir(parents=True)
        (t / "data/regen/harj_struct" / w / "x" / "r.parquet").write_bytes(w.encode())
        (t / "docs/otchety/harj_struct" / w).mkdir(parents=True)
        (t / "docs/otchety/harj_struct" / w / "SUMMARY.csv").write_text(w)
    (t / "models_v2/s18").mkdir(parents=True)
    for m in ("w1_eval", "wa_core", "wo_core", "wp_core", "wq_core", "wr_core", "ws_core", "wt_core", "wu_core", "wv_core", "wx_core", "wy_free"):
        (t / "models_v2/s18" / (m + ".py")).write_text("x = 1\n")
    for a, v in (("ROOT", t), ("H", t / "data/regen"), ("DIRS", []), ("FILES", [])):
        monkeypatch.setattr(G, a, v)
    return t


def _check_w10(s):
    res = lambda w: "data/regen/harj_struct/%s/x/r.parquet" % w
    doc = lambda w: "docs/otchety/harj_struct/%s/SUMMARY.csv" % w
    assert all(res(w) in s and doc(w) in s for w in ("W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8", "W9")) and res("W10") not in s and doc("W10") not in s
    assert all("models_v2/s18/w%s_core.py" % m in s for m in "opqrstuvx") and "models_v2/s18/wy_free.py" not in s


def test_snapshot_w10_guards_w1_to_w9_incl_wx_module_but_not_own_wave(guarded):
    G.WAVE[0] = "W10"
    _check_w10(set(G.snapshot()))


def test_mutation_earlier_le_instead_of_lt_is_caught(guarded, monkeypatch):
    def earlier_le(wave):
        k = int(wave[1:])
        ws = ["W1"] + [w for w in G.WAVE_TEAMS if int(w[1:]) <= k]       # мутант: `<` → `<=`
        mods = tuple(p for w in ws for p in (G.W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in G.WAVE_TEAMS[w])))
        return [d for w in ws for d in (G.H / "harj_struct" / w, G.ROOT / "docs/otchety/harj_struct" / w)], mods
    monkeypatch.setattr(G, "_earlier", earlier_le)
    G.WAVE[0] = "W10"
    with pytest.raises(AssertionError):
        _check_w10(set(G.snapshot()))


@pytest.mark.parametrize("what", ["1", "2", "3", "4", "5", "6", "7", "8", "9"])
def test_compare_w10_catches_changes_in_w1_to_w9_but_not_own_dir(guarded, what):
    G.WAVE[0] = "W10"
    s = G.snapshot()
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what)).write_bytes(b"zz")
    assert G.compare(s, G.snapshot()) != []
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what)).write_bytes(("W" + what).encode())
    (guarded / "data/regen/harj_struct/W10/x/r.parquet").write_bytes(b"own")
    assert G.compare(s, G.snapshot()) == []


@pytest.mark.parametrize("mod,caught", [("wq_core", True), ("wr_core", True), ("wv_core", True), ("wx_core", True), ("wy_free", False)])
def test_compare_w10_catches_change_in_wq_wx_modules_not_wy(guarded, mod, caught):
    G.WAVE[0] = "W10"
    s = G.snapshot()
    (guarded / "models_v2/s18" / (mod + ".py")).write_text("x = 2\n")
    assert bool(G.compare(s, G.snapshot())) is caught


def test_guard_team_y_scan_and_foreign_import(tmp_path, capsys):
    assert G.main(["--wave", "W10", "--team", "Y"]) in (0, 1) and capsys.readouterr().out.startswith("team Y:")
    for wave in ("W1", "W9"):
        assert G.main(["--wave", wave, "--team", "Y"]) == 1 and "∉" in capsys.readouterr().out
    for x in "ABCDEFGHIJKLMNOPQRSTUVXZ":
        assert G.main(["--wave", "W10", "--team", x]) == 1 and "∉ Y" in capsys.readouterr().out
    assert G.main(["--wave", "W15"]) == 2
    d = tmp_path / "models_v2/s18"
    d.mkdir(parents=True)
    (d / "wy_m.py").write_text("from models_v2.s18 import wq_core\nfrom models_v2.s18 import wx_core\nfrom models_v2.s18 import wy_core\n", encoding="utf-8")
    assert G.team_scan("Y", root=tmp_path) == []                 # единственная команда: фильтр чужих — только у многокомандных волн
    (d / "wy_m.py").write_text('from pathlib import Path\ndef f(df):\n    df.to_parquet("data/regen/harj_struct/W10/Y/x.parquet")\n', encoding="utf-8")
    assert G.team_scan("Y", root=tmp_path) == []
    for w in ("W9/X", "W8/U", "W6/Q", "W10/Z"):
        (d / "wy_m.py").write_text('from pathlib import Path\ndef f(df):\n    df.to_parquet("data/regen/harj_struct/%s/x.parquet")\n' % w, encoding="utf-8")
        assert G.team_scan("Y", root=tmp_path) != [], w


@pytest.fixture
def q(tmp_path, monkeypatch):
    base = tmp_path / "W1"
    for a, v in (("BASE", base), ("LOG", base / "queue.log"), ("SLOTS", base / ".slots"), ("ROOT", tmp_path)):
        monkeypatch.setattr(Q, a, v)
    monkeypatch.setattr(Q, "refuse_reason", lambda path=None: "")
    return dict(cmd=[sys.executable, "-c", "pass"])


def test_queue_y_only_with_wave_w10(q):
    assert all(Q.run("Y", 1, 4, 0.0, q["cmd"], w) == 3 for w in ("W1", "W2", "W9", "W11"))
    assert Q.run("Y", 1, 4, 0.0, q["cmd"], "W10") == 0 and "\tY\t" in Q.LOG.read_text(encoding="utf-8")
    assert Q.main(["run", "--team", "Y", "--threads", "1", "--wave", "W10", "--"] + q["cmd"]) == 0
    assert Q.main(["run", "--team", "Y", "--threads", "1", "--"] + q["cmd"]) == 3


def test_queue_other_teams_refused_in_w10_and_x_still_ok_in_w9(q):
    assert all(Q.run(x, 1, 4, 0.0, q["cmd"], "W10") == 3 for x in "XZSRQ")
    assert Q.run("X", 1, 4, 0.0, q["cmd"], "W9") == 0 and Q.run("Y", 1, 4, 0.0, q["cmd"], "W9") == 3
    assert all(Q.run(x, 1, 4, 0.0, q["cmd"], "W8") == 0 for x in "STUV")


def test_a_frozen_allows_w10_line_in_current_file():
    import test_s18_wq_ver as V
    raw = (V.ROOT / V.W2).read_text(encoding="utf-8")
    assert '"W10": "Y"' in raw      # строка волны на месте (иначе тест слеп); допуск — правило a_frozen из W7
    V.a_frozen(texts={V.W2: raw.encode("utf-8")})


def test_zz_real_files_untouched_by_this_module():
    assert _real_state() == REAL0
