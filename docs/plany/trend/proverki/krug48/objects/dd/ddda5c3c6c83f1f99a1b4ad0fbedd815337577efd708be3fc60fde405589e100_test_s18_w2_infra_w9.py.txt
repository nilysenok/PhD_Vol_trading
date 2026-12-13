"""W9-INFRA-T: волна W9 (команда X) в обобщённых `w1_reg` / `w1_guard` / `w1_queue` (таблица `WAVE_TEAMS`, `wave_cfg`): строка `W9-N:` на временном плане (только tmp_path), база — ключи `S.W8.*`,
ключ `S.W9.X.registered`, rmax и резерв по сумме `S.W9.*`, снимок guard W9 охраняет W1…W8 (в том числе модули `wq_`, `wr_`, `ws_…wv_`, не `wx_`).
Волна — глобальное состояние: фикстура возвращает W1 (№ 43/52). Подмены — monkeypatch; модули — боевые или копии из `W1_MUT_DIR`. Плана W9 в дереве ещё нет: условная строка и размеры — только в tmp_path.
Последний тест сверяет sha боевых CHECKPOINT / ALL_TRIALS и файлов docs W1…W8 с моментом импорта (W9 исключён: туда пишет команда)."""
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

LINE9 = "W9-N: base_n=1038 base_nw=3781 res=4 res_w=8 rmax=2"
N9, NW9 = 1038 + 4, 3781 + 8
ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    d = os.environ.get("W1_MUT_DIR")
    if d and (Path(d) / (name + ".py")).exists():
        spec = importlib.util.spec_from_file_location(name + "_w9t", Path(d) / (name + ".py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    return importlib.import_module("models_v2.s18." + name)


G, Q = _load("w1_guard"), _load("w1_queue")


def _real_state():
    fs = [Path(RG.CKPT), Path(RG.TRIALS)] + [p for w in range(1, 9) for p in sorted((ROOT / ("docs/otchety/harj_struct/W%d" % w)).rglob("*")) if p.is_file()]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in fs if p.exists()}


REAL0 = _real_state()


@pytest.fixture(autouse=True)
def _wave_isolation():
    assert RG.WAVE[0] == "W1" and G.WAVE[0] == "W1", "волна протекла из предыдущего теста (№ 43/52)"
    yield
    RG.use_wave("W1")
    G.WAVE[0] = "W1"


def plan(tmp, text=None):
    p = tmp / "W9_STAT_PLAN.md"
    p.write_text(LINE9 + "\n" if text is None else text, encoding="utf-8")
    return p


def world(tmp, extra=None, w8=True):
    w = w1world(tmp)
    base = {"S.W1.A.registered": dict(n=933, n_wide=3571, rows=1), "S.W7.R.registered": dict(n=1027, n_wide=3759, rows=1), "plain": {"x": 1}}
    if w8:
        base["S.W8.S.registered"] = dict(n=1038, n_wide=3781, rows=4)      # база W9 — N волны W8
        base["S.W8.U.registered"] = dict(n=1038, n_wide=3781, rows=3)
    w["ckpt"].write_text(dump({**base, **(extra or {})}), encoding="utf-8")
    return w


def team_x(w, ids=None):
    kw = _team(w, "X", ids)
    rewrite_reg(kw, lambda m: [r.update(role="main" if i == 0 else "ctrl") for i, r in enumerate(m["rows"])])
    return kw


def test_wave_cfg_and_table():
    W = RG.W2
    assert W.WAVE_TEAMS["W9"] == "X" and W.WAVE_TEAMS["W8"] == "STUV" and W.wave_cfg("W9")[0] == ("X",)
    assert W.wave_cfg("W9")[3].name == "W9_STAT_PLAN.md" and W.wave_cfg("W9")[2].name == "W9" and W.wave_cfg("W9")[1].name == "W9"
    assert W.PREV["W9"] == "S.W8." and W.PREV["W8"] == "S.W7." and "X" in W.LATER_TEAMS and all(x in W.LATER_TEAMS for x in "STUV")


def test_known_answer_n_from_w9_line_key_and_plan_sha(tmp_path):
    p = plan(tmp_path)
    RG.use_wave("W9", p)
    assert RG.WAVE[0] == "W9" and RG.TEAMS == ("X",) and RG.key_of("X") == "S.W9.X.registered"
    kw = team_x(world(tmp_path), ["X0"])
    assert reg(kw) == 1
    k = json.loads(kw["ckpt"].read_text(encoding="utf-8"))["S.W9.X.registered"]
    assert (k["n"], k["n_wide"], k["n_base"], k["n_wide_base"], k["rows"]) == (N9, NW9, 1038, 3781, 1) and k["plan_sha256"] == sha(p) and chk(kw) == []


@pytest.mark.parametrize("rows,used,ok", [(2, 0, True), (3, 0, False), (2, 2, True), (1, 3, True), (2, 3, False), (1, 4, False)])
def test_rmax_2_and_reserve_4_sum_over_all_s_w9(tmp_path, rows, used, ok):
    """Условный план res=4 при rmax=2: rmax и резерв проверяются независимо; резерв — по сумме всех S.W9.* (чужая запись той же волны)."""
    RG.use_wave("W9", plan(tmp_path))
    extra = {"S.W9.Z.registered": dict(n=N9, n_wide=NW9, rows=used)} if used else None
    kw = team_x(world(tmp_path, extra=extra), ["X%d" % i for i in range(rows)])
    before = snap(kw)
    if ok:
        reg(kw)
        return
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


@pytest.mark.parametrize("name", ["no_w8_key", "w7_keys_only", "w8_key_n_1027", "w8_key_wide_wrong", "other_key_above_base"])
def test_base_of_w9_is_s_w8_keys(tmp_path, name):
    RG.use_wave("W9", plan(tmp_path))
    w = world(tmp_path, w8=name not in ("no_w8_key", "w7_keys_only"))
    cp = json.loads(w["ckpt"].read_text(encoding="utf-8"))
    if name == "w7_keys_only":      # ключ W7 с N = базе W9: при базе «не из S.W8.*» (мутант) регистрация прошла бы
        cp["S.W7.R.registered"] = dict(n=1038, n_wide=3781, rows=1)
    cp.update({"w8_key_n_1027": {"S.W8.S.registered": dict(n=1027, n_wide=3781, rows=4)}, "w8_key_wide_wrong": {"S.W8.S.registered": dict(n=1038, n_wide=3759, rows=4)},
               "other_key_above_base": {"S.AA.registered": dict(n=1100, n_wide=3000)}}.get(name, {}))
    w["ckpt"].write_text(dump(cp), encoding="utf-8")
    kw = team_x(w, ["X0"])
    before = snap(kw)
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


@pytest.mark.parametrize("text", [None, "# нет\n", "W8-N: base_n=1038 base_nw=3781 res=4 res_w=8 rmax=2\n", "W9-N: base_n=1038 base_nw=3781 res=4 res_w=8\n",
                                  "W9-N: base_n=1038 base_nw=3781 res=1 res_w=2 rmax=2\n", "W9-N: base_n=1038 base_nw=3781 res=4 res_w=8 rmax=0\n"])
def test_w9_plan_without_valid_line_refuses_and_wave_stays(tmp_path, text):
    p = tmp_path / "W9_STAT_PLAN.md"            # None — плана нет; rmax=2 при res=1 — rmax > res; rmax=0; W8-N — чужая метка волны
    if text is not None:
        p.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit):
        RG.use_wave("W9", p)
    assert RG.WAVE[0] == "W1" and RG.TEAMS == tuple("ABCDEF")


def test_unknown_wave_w11_refused(tmp_path):
    with pytest.raises(SystemExit):
        RG.use_wave("W15", plan(tmp_path, LINE9 + "\nW15-N: base_n=1038 base_nw=3781 res=4 res_w=8 rmax=2\n"))
    assert RG.WAVE[0] == "W1"


def test_team_x_refused_in_other_waves_and_other_teams_in_w9(tmp_path):
    w = world(tmp_path)
    x, s = team_x(w, ["X0"]), _team(w, "S", ["S0"])
    rewrite_reg(s, lambda m: [r.update(role="main") for r in m["rows"]])      # у S корректный манифест: отказ — только из-за команды, не из-за ролей
    with pytest.raises(SystemExit):
        reg(x)                                                     # W1: X не принимается
    RG.use_wave("W9", plan(tmp_path))
    with pytest.raises(SystemExit):
        reg(s)                                                     # W9: S (W8) не принимается
    p8 = tmp_path / "W8_STAT_PLAN.md"
    p8.write_text("W8-N: base_n=1027 base_nw=3759 res=16 res_w=32 rmax=4\n", encoding="utf-8")
    RG.use_wave("W8", p8)
    with pytest.raises(SystemExit):
        reg(x)                                                     # W8: X не принимается


@pytest.fixture
def guarded(tmp_path, monkeypatch):
    t = tmp_path
    for w in ("W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8", "W9"):
        (t / "data/regen/harj_struct" / w / "x").mkdir(parents=True)
        (t / "data/regen/harj_struct" / w / "x" / "r.parquet").write_bytes(w.encode())
        (t / "docs/otchety/harj_struct" / w).mkdir(parents=True)
        (t / "docs/otchety/harj_struct" / w / "SUMMARY.csv").write_text(w)
    (t / "models_v2/s18").mkdir(parents=True)
    for m in ("w1_eval", "wa_core", "wo_core", "wp_core", "wq_core", "wr_core", "ws_core", "wt_core", "wu_core", "wv_core", "wx_free"):
        (t / "models_v2/s18" / (m + ".py")).write_text("x = 1\n")
    for a, v in (("ROOT", t), ("H", t / "data/regen"), ("DIRS", []), ("FILES", [])):
        monkeypatch.setattr(G, a, v)
    return t


def _check_w9(s):
    res = lambda w: "data/regen/harj_struct/%s/x/r.parquet" % w
    doc = lambda w: "docs/otchety/harj_struct/%s/SUMMARY.csv" % w
    assert all(res(w) in s and doc(w) in s for w in ("W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8")) and res("W9") not in s and doc("W9") not in s
    assert all("models_v2/s18/w%s_core.py" % m in s for m in "pqrstuv") and "models_v2/s18/wx_free.py" not in s


def test_snapshot_w9_guards_w1_to_w8_incl_ws_wv_modules_but_not_own_wave(guarded):
    G.WAVE[0] = "W9"
    _check_w9(set(G.snapshot()))


def test_mutation_earlier_le_instead_of_lt_is_caught(guarded, monkeypatch):
    def earlier_le(wave):
        k = int(wave[1:])
        ws = ["W1"] + [w for w in G.WAVE_TEAMS if int(w[1:]) <= k]       # мутант: `<` → `<=`
        mods = tuple(p for w in ws for p in (G.W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in G.WAVE_TEAMS[w])))
        return [d for w in ws for d in (G.H / "harj_struct" / w, G.ROOT / "docs/otchety/harj_struct" / w)], mods
    monkeypatch.setattr(G, "_earlier", earlier_le)
    G.WAVE[0] = "W9"
    with pytest.raises(AssertionError):
        _check_w9(set(G.snapshot()))


@pytest.mark.parametrize("what", ["1", "2", "3", "4", "5", "6", "7", "8"])
def test_compare_w9_catches_changes_in_w1_to_w8_but_not_own_dir(guarded, what):
    G.WAVE[0] = "W9"
    s = G.snapshot()
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what)).write_bytes(b"zz")
    assert G.compare(s, G.snapshot()) != []
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what)).write_bytes(("W" + what).encode())
    (guarded / "data/regen/harj_struct/W9/x/r.parquet").write_bytes(b"own")
    assert G.compare(s, G.snapshot()) == []


@pytest.mark.parametrize("mod,caught", [("wq_core", True), ("wr_core", True), ("ws_core", True), ("wv_core", True), ("wx_free", False)])
def test_compare_w9_catches_change_in_wq_wv_modules_not_wx(guarded, mod, caught):
    G.WAVE[0] = "W9"
    s = G.snapshot()
    (guarded / "models_v2/s18" / (mod + ".py")).write_text("x = 2\n")
    assert bool(G.compare(s, G.snapshot())) is caught


def test_guard_team_x_scan_and_foreign_import(tmp_path, capsys):
    assert G.main(["--wave", "W9", "--team", "X"]) in (0, 1) and capsys.readouterr().out.startswith("team X:")
    for wave in ("W1", "W8"):
        assert G.main(["--wave", wave, "--team", "X"]) == 1 and "∉" in capsys.readouterr().out
    for x in "ABCDEFGHIJKLMNOPQRSTUV":
        assert G.main(["--wave", "W9", "--team", x]) == 1 and "∉ X" in capsys.readouterr().out
    assert G.main(["--wave", "W15"]) == 2
    d = tmp_path / "models_v2/s18"
    d.mkdir(parents=True)
    (d / "wx_m.py").write_text("from models_v2.s18 import wq_core\nfrom models_v2.s18 import wu_core\nfrom models_v2.s18 import wx_core\n", encoding="utf-8")
    assert G.team_scan("X", root=tmp_path) == []                 # единственная команда: фильтр чужих — только у многокомандных волн
    (d / "wx_m.py").write_text('from pathlib import Path\ndef f(df):\n    df.to_parquet("data/regen/harj_struct/W9/X/x.parquet")\n', encoding="utf-8")
    assert G.team_scan("X", root=tmp_path) == []
    for w in ("W8/U", "W6/Q", "W9/Y"):
        (d / "wx_m.py").write_text('from pathlib import Path\ndef f(df):\n    df.to_parquet("data/regen/harj_struct/%s/x.parquet")\n' % w, encoding="utf-8")
        assert G.team_scan("X", root=tmp_path) != [], w


@pytest.fixture
def q(tmp_path, monkeypatch):
    base = tmp_path / "W1"
    for a, v in (("BASE", base), ("LOG", base / "queue.log"), ("SLOTS", base / ".slots"), ("ROOT", tmp_path)):
        monkeypatch.setattr(Q, a, v)
    monkeypatch.setattr(Q, "refuse_reason", lambda path=None: "")
    return dict(cmd=[sys.executable, "-c", "pass"])


def test_queue_x_only_with_wave_w9(q):
    assert all(Q.run("X", 1, 4, 0.0, q["cmd"], w) == 3 for w in ("W1", "W2", "W8", "W10"))
    assert Q.run("X", 1, 4, 0.0, q["cmd"], "W9") == 0 and "\tX\t" in Q.LOG.read_text(encoding="utf-8")
    assert Q.main(["run", "--team", "X", "--threads", "1", "--wave", "W9", "--"] + q["cmd"]) == 0
    assert Q.main(["run", "--team", "X", "--threads", "1", "--"] + q["cmd"]) == 3


def test_queue_other_teams_refused_in_w9_and_stuv_still_ok_in_w8(q):
    assert all(Q.run(x, 1, 4, 0.0, q["cmd"], "W9") == 3 for x in "SRQ")
    assert all(Q.run(x, 1, 4, 0.0, q["cmd"], "W8") == 0 for x in "STUV") and Q.run("X", 1, 4, 0.0, q["cmd"], "W8") == 3


def test_a_frozen_allows_w9_line_in_current_file():
    import test_s18_wq_ver as V
    raw = (V.ROOT / V.W2).read_text(encoding="utf-8")
    assert '"W9": "X"' in raw      # строка волны на месте (иначе тест слеп); допуск — правило a_frozen из W7
    V.a_frozen(texts={V.W2: raw.encode("utf-8")})


def test_zz_real_files_untouched_by_this_module():
    assert _real_state() == REAL0
