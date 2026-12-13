"""W11-INFRA-T: волна W11 (команда Z) в обобщённых `w1_reg` / `w1_guard` / `w1_queue` (таблица `WAVE_TEAMS`, `wave_cfg`): строка `W11-N:` (план W11 есть в дереве; здесь — условный план в tmp_path и сверка боевого),
база — ключи `S.W10.*.registered` (`S.W10.Y.registered`: 1043 / 3791; ключ `S.W10.Y.eval` в базу не входит), ключ `S.W11.Z.registered`, rmax и резерв по сумме `S.W11.*`, снимок guard W11 охраняет W1…W10 (в том числе модули `wq_`…`wy_`, не `wz_`).
Волна — глобальное состояние: фикстура возвращает W1 (№ 43/52). Подмены — monkeypatch; модули — боевые или копии из `W1_MUT_DIR`. Реальная регистрация W11 не запускается.
Последний тест сверяет sha боевых CHECKPOINT / ALL_TRIALS и файлов docs W1…W10 с моментом импорта (W11 исключён: туда пишет команда)."""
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

LINE11 = "W11-N: base_n=1043 base_nw=3791 res=2 res_w=4 rmax=2"
N11, NW11 = 1043 + 2, 3791 + 4
ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    d = os.environ.get("W1_MUT_DIR")
    if d and (Path(d) / (name + ".py")).exists():
        spec = importlib.util.spec_from_file_location(name + "_w11t", Path(d) / (name + ".py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    return importlib.import_module("models_v2.s18." + name)


G, Q = _load("w1_guard"), _load("w1_queue")


def _real_state():
    fs = [Path(RG.CKPT), Path(RG.TRIALS)] + [p for w in range(1, 11) for p in sorted((ROOT / ("docs/otchety/harj_struct/W%d" % w)).rglob("*")) if p.is_file()]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in fs if p.exists()}


REAL0 = _real_state()


@pytest.fixture(autouse=True)
def _wave_isolation():
    assert RG.WAVE[0] == "W1" and G.WAVE[0] == "W1", "волна протекла из предыдущего теста (№ 43/52)"
    yield
    RG.use_wave("W1")
    G.WAVE[0] = "W1"


def plan(tmp, text=None):
    p = tmp / "W11_STAT_PLAN.md"
    p.write_text(LINE11 + "\n" if text is None else text, encoding="utf-8")
    return p


def world(tmp, extra=None, w10=True):
    w = w1world(tmp)
    base = {"S.W1.A.registered": dict(n=933, n_wide=3571, rows=1), "S.W8.S.registered": dict(n=1038, n_wide=3781, rows=4),
            "S.W9.X.registered": dict(n=1040, n_wide=3785, rows=2), "plain": {"x": 1}}
    if w10:
        base["S.W10.Y.registered"] = dict(n=1043, n_wide=3791, rows=3)      # база W11 — N волны W10
        base["S.W10.Y.eval"] = {"boot": 10000, "boot_seed": 0, "n_rows": 7}      # ключ оценки W10 (без n): в базу не входит
    w["ckpt"].write_text(dump({**base, **(extra or {})}), encoding="utf-8")
    return w


def team_z(w, ids=None):
    kw = _team(w, "Z", ids)
    rewrite_reg(kw, lambda m: [r.update(role="main" if i == 0 else "ctrl") for i, r in enumerate(m["rows"])])
    return kw


def test_wave_cfg_and_table():
    W = RG.W2
    assert W.WAVE_TEAMS["W11"] == "Z" and W.WAVE_TEAMS["W10"] == "Y" and W.wave_cfg("W11")[0] == ("Z",)
    assert W.wave_cfg("W11")[3].name == "W11_STAT_PLAN.md" and W.wave_cfg("W11")[2].name == "W11" and W.wave_cfg("W11")[1].name == "W11"
    assert W.PREV["W11"] == "S.W10." and W.PREV["W10"] == "S.W9." and "Z" in W.LATER_TEAMS and all(x in W.LATER_TEAMS for x in "STUVXY")


def test_real_plan_line_gives_n_1045_3795():
    """Боевой `W11_STAT_PLAN.md`: N 1045 / 3795 над базой 1043 / 3791, rmax 2, резерв 2 (план статистика)."""
    n, nb, nw, wb, rmax, res = RG.W2.plan_n(ROOT / "docs/otchety/harj_struct/W11/W11_STAT_PLAN.md", "W11")
    assert (n, nb, nw, wb, rmax, res) == (1045, 1043, 3795, 3791, 2, 2)


def test_known_answer_n_from_w11_line_key_and_plan_sha(tmp_path):
    p = plan(tmp_path)
    RG.use_wave("W11", p)
    assert RG.WAVE[0] == "W11" and RG.TEAMS == ("Z",) and RG.key_of("Z") == "S.W11.Z.registered"
    kw = team_z(world(tmp_path), ["Z0"])
    assert reg(kw) == 1
    k = json.loads(kw["ckpt"].read_text(encoding="utf-8"))["S.W11.Z.registered"]
    assert (k["n"], k["n_wide"], k["n_base"], k["n_wide_base"], k["rows"]) == (N11, NW11, 1043, 3791, 1) and k["plan_sha256"] == sha(p) and chk(kw) == []


def test_draft_manifest_main_and_ctrl_registered_and_n_is_base_plus_res(tmp_path):
    """Черновик ролей команды Z (план W11): main + один ctrl (сдвиг состояния) — две строки = rmax 2; N = база + res (не + строки)."""
    RG.use_wave("W11", plan(tmp_path))
    kw = _team(world(tmp_path), "Z", ["W11-Z1", "W11-Z1e"])
    rewrite_reg(kw, lambda m: [r.update(role=ro, **ex) for r, (ro, ex) in zip(m["rows"], (("main", {}), ("ctrl", {"vs": ["W11-Z1"]})))])
    assert reg(kw) == 2
    k = json.loads(kw["ckpt"].read_text(encoding="utf-8"))["S.W11.Z.registered"]
    assert (k["n"], k["n_wide"], k["rows"]) == (N11, NW11, 2) and chk(kw) == []


@pytest.mark.parametrize("rows,used,ok", [(1, 0, True), (2, 0, True), (3, 0, False), (1, 1, True), (2, 1, False), (1, 2, False)])
def test_rmax_2_and_reserve_2_sum_over_all_s_w11(tmp_path, rows, used, ok):
    """План W11 (res=2, rmax=2): rmax и резерв проверяются независимо; резерв — по сумме всех S.W11.* (чужая запись той же волны)."""
    RG.use_wave("W11", plan(tmp_path))
    extra = {"S.W11.Y.registered": dict(n=N11, n_wide=NW11, rows=used)} if used else None
    kw = team_z(world(tmp_path, extra=extra), ["Z%d" % i for i in range(rows)])
    before = snap(kw)
    if ok:
        reg(kw)
        return
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


@pytest.mark.parametrize("rows,ok", [(2, True), (3, False)])
def test_rmax_independent_of_reserve_on_conditional_plan(tmp_path, rows, ok):
    """В плане W11 res = rmax = 2, поэтому rmax не отличим от резерва (класс № 191): условный план res=4, rmax=2 в tmp_path — три строки отказаны именно по rmax."""
    RG.use_wave("W11", plan(tmp_path, "W11-N: base_n=1043 base_nw=3791 res=4 res_w=8 rmax=2\n"))
    kw = team_z(world(tmp_path), ["Z%d" % i for i in range(rows)])
    before = snap(kw)
    if ok:
        reg(kw)
        return
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


@pytest.mark.parametrize("name", ["no_w10_key", "w9_keys_only", "w10_key_n_1040", "w10_key_wide_wrong", "other_key_above_base"])
def test_base_of_w11_is_s_w10_keys(tmp_path, name):
    RG.use_wave("W11", plan(tmp_path))
    w = world(tmp_path, w10=name != "no_w10_key")
    cp = json.loads(w["ckpt"].read_text(encoding="utf-8"))
    if name == "w9_keys_only":      # все ключи S.W9.* = базе W11: при базе «не из S.W10.*» (мутант) регистрация прошла бы, честная — нет ключей S.W10.*
        cp.pop("S.W10.Y.registered")
        cp["S.W9.X.registered"] = dict(n=1043, n_wide=3791, rows=3)
        cp["S.W8.S.registered"] = dict(n=1043, n_wide=3791, rows=4)
    cp.update({"w10_key_n_1040": {"S.W10.Y.registered": dict(n=1040, n_wide=3791, rows=3)}, "w10_key_wide_wrong": {"S.W10.Y.registered": dict(n=1043, n_wide=3785, rows=3)},
               "other_key_above_base": {"S.AA.registered": dict(n=1100, n_wide=3000)}}.get(name, {}))
    w["ckpt"].write_text(dump(cp), encoding="utf-8")
    kw = team_z(w, ["Z0"])
    before = snap(kw)
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


def test_w10_eval_key_is_not_part_of_base(tmp_path):
    """Ключ `S.W10.Y.eval` (результат оценки W10) не участвует в базе: с ним и без него регистрация даёт одно N; подмена его n не ломает регистрацию."""
    RG.use_wave("W11", plan(tmp_path))
    w = world(tmp_path, extra={"S.W10.Y.eval": {"boot": 10000, "n": 9999, "n_wide": 9999}})
    kw = team_z(w, ["Z0"])
    assert reg(kw) == 1
    k = json.loads(kw["ckpt"].read_text(encoding="utf-8"))["S.W11.Z.registered"]
    assert (k["n"], k["n_wide"]) == (N11, NW11)


@pytest.mark.parametrize("text", [None, "# нет\n", "W10-N: base_n=1043 base_nw=3791 res=2 res_w=4 rmax=2\n", "W11-N: base_n=1043 base_nw=3791 res=2 res_w=4\n",
                                  "W11-N: base_n=1043 base_nw=3791 res=1 res_w=2 rmax=2\n", "W11-N: base_n=1043 base_nw=3791 res=2 res_w=4 rmax=0\n"])
def test_w11_plan_without_valid_line_refuses_and_wave_stays(tmp_path, text):
    p = tmp_path / "W11_STAT_PLAN.md"            # None — плана нет; rmax=2 при res=1 — rmax > res; rmax=0; W10-N — чужая метка волны
    if text is not None:
        p.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit):
        RG.use_wave("W11", p)
    assert RG.WAVE[0] == "W1" and RG.TEAMS == tuple("ABCDEF")


def test_unknown_wave_w12_refused(tmp_path):
    with pytest.raises(SystemExit):
        RG.use_wave("W15", plan(tmp_path, LINE11 + "\nW15-N: base_n=1043 base_nw=3791 res=2 res_w=4 rmax=2\n"))
    assert RG.WAVE[0] == "W1"


def test_team_z_refused_in_other_waves_and_other_teams_in_w11(tmp_path):
    w = world(tmp_path)
    z = team_z(w, ["Z0"])
    for other in "XY":            # X — команда W9, Y — команда W10
        o = _team(w, other, [other + "0"])
        rewrite_reg(o, lambda m: [r.update(role="main") for r in m["rows"]])      # у чужой команды корректный манифест: отказ — только из-за команды, не из-за ролей
        RG.use_wave("W11", plan(tmp_path))
        with pytest.raises(SystemExit):
            reg(o)
        RG.use_wave("W1")
    with pytest.raises(SystemExit):
        reg(z)                                                     # W1: Z не принимается
    for wave, line in (("W10", "W10-N: base_n=1040 base_nw=3785 res=4 res_w=8 rmax=2\n"), ("W9", "W9-N: base_n=1038 base_nw=3781 res=4 res_w=8 rmax=2\n")):
        p = tmp_path / ("%s_STAT_PLAN.md" % wave)
        p.write_text(line, encoding="utf-8")
        RG.use_wave(wave, p)
        with pytest.raises(SystemExit):
            reg(z)                                                 # W10, W9: Z не принимается
        RG.use_wave("W1")


@pytest.fixture
def guarded(tmp_path, monkeypatch):
    t = tmp_path
    for w in ("W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8", "W9", "W10", "W11"):
        (t / "data/regen/harj_struct" / w / "x").mkdir(parents=True)
        (t / "data/regen/harj_struct" / w / "x" / "r.parquet").write_bytes(w.encode())
        (t / "docs/otchety/harj_struct" / w).mkdir(parents=True)
        (t / "docs/otchety/harj_struct" / w / "SUMMARY.csv").write_text(w)
    (t / "models_v2/s18").mkdir(parents=True)
    for m in ("w1_eval", "wa_core", "wo_core", "wp_core", "wq_core", "wr_core", "ws_core", "wt_core", "wu_core", "wv_core", "wx_core", "wy_core", "wz_free"):
        (t / "models_v2/s18" / (m + ".py")).write_text("x = 1\n")
    for a, v in (("ROOT", t), ("H", t / "data/regen"), ("DIRS", []), ("FILES", [])):
        monkeypatch.setattr(G, a, v)
    return t


def _check_w11(s):
    res = lambda w: "data/regen/harj_struct/%s/x/r.parquet" % w
    doc = lambda w: "docs/otchety/harj_struct/%s/SUMMARY.csv" % w
    assert all(res(w) in s and doc(w) in s for w in ("W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8", "W9", "W10")) and res("W11") not in s and doc("W11") not in s
    assert all("models_v2/s18/w%s_core.py" % m in s for m in "opqrstuvxy") and "models_v2/s18/wz_free.py" not in s


def test_snapshot_w11_guards_w1_to_w10_incl_wy_module_but_not_own_wave(guarded):
    G.WAVE[0] = "W11"
    _check_w11(set(G.snapshot()))


def test_mutation_earlier_le_instead_of_lt_is_caught(guarded, monkeypatch):
    def earlier_le(wave):
        k = int(wave[1:])
        ws = ["W1"] + [w for w in G.WAVE_TEAMS if int(w[1:]) <= k]       # мутант: `<` → `<=`
        mods = tuple(p for w in ws for p in (G.W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in G.WAVE_TEAMS[w])))
        return [d for w in ws for d in (G.H / "harj_struct" / w, G.ROOT / "docs/otchety/harj_struct" / w)], mods
    monkeypatch.setattr(G, "_earlier", earlier_le)
    G.WAVE[0] = "W11"
    with pytest.raises(AssertionError):
        _check_w11(set(G.snapshot()))


@pytest.mark.parametrize("what", ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"])
def test_compare_w11_catches_changes_in_w1_to_w10_but_not_own_dir(guarded, what):
    G.WAVE[0] = "W11"
    s = G.snapshot()
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what)).write_bytes(b"zz")
    assert G.compare(s, G.snapshot()) != []
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what)).write_bytes(("W" + what).encode())
    (guarded / "data/regen/harj_struct/W11/x/r.parquet").write_bytes(b"own")
    assert G.compare(s, G.snapshot()) == []


@pytest.mark.parametrize("mod,caught", [("wq_core", True), ("wr_core", True), ("wx_core", True), ("wy_core", True), ("wz_free", False)])
def test_compare_w11_catches_change_in_wq_wy_modules_not_wz(guarded, mod, caught):
    G.WAVE[0] = "W11"
    s = G.snapshot()
    (guarded / "models_v2/s18" / (mod + ".py")).write_text("x = 2\n")
    assert bool(G.compare(s, G.snapshot())) is caught


def test_guard_team_z_scan_and_foreign_import(tmp_path, capsys):
    assert G.main(["--wave", "W11", "--team", "Z"]) in (0, 1) and capsys.readouterr().out.startswith("team Z:")
    for wave in ("W1", "W10"):
        assert G.main(["--wave", wave, "--team", "Z"]) == 1 and "∉" in capsys.readouterr().out
    for x in "ABCDEFGHIJKLMNOPQRSTUVXY":
        assert G.main(["--wave", "W11", "--team", x]) == 1 and "∉ Z" in capsys.readouterr().out
    assert G.main(["--wave", "W15"]) == 2
    d = tmp_path / "models_v2/s18"
    d.mkdir(parents=True)
    (d / "wz_m.py").write_text("from models_v2.s18 import wq_core\nfrom models_v2.s18 import wy_core\nfrom models_v2.s18 import wz_core\n", encoding="utf-8")
    assert G.team_scan("Z", root=tmp_path) == []                 # единственная команда: фильтр чужих — только у многокомандных волн
    (d / "wz_m.py").write_text('from pathlib import Path\ndef f(df):\n    df.to_parquet("data/regen/harj_struct/W11/Z/x.parquet")\n', encoding="utf-8")
    assert G.team_scan("Z", root=tmp_path) == []
    for w in ("W10/Y", "W9/X", "W8/U", "W6/Q"):
        (d / "wz_m.py").write_text('from pathlib import Path\ndef f(df):\n    df.to_parquet("data/regen/harj_struct/%s/x.parquet")\n' % w, encoding="utf-8")
        assert G.team_scan("Z", root=tmp_path) != [], w


@pytest.fixture
def q(tmp_path, monkeypatch):
    base = tmp_path / "W1"
    for a, v in (("BASE", base), ("LOG", base / "queue.log"), ("SLOTS", base / ".slots"), ("ROOT", tmp_path)):
        monkeypatch.setattr(Q, a, v)
    monkeypatch.setattr(Q, "refuse_reason", lambda path=None: "")
    return dict(cmd=[sys.executable, "-c", "pass"])


def test_queue_z_only_with_wave_w11(q):
    assert all(Q.run("Z", 1, 4, 0.0, q["cmd"], w) == 3 for w in ("W1", "W2", "W9", "W10", "W12"))
    assert Q.run("Z", 1, 4, 0.0, q["cmd"], "W11") == 0 and "\tZ\t" in Q.LOG.read_text(encoding="utf-8")
    assert Q.main(["run", "--team", "Z", "--threads", "1", "--wave", "W11", "--"] + q["cmd"]) == 0
    assert Q.main(["run", "--team", "Z", "--threads", "1", "--"] + q["cmd"]) == 3


def test_queue_other_teams_refused_in_w11_and_y_still_ok_in_w10(q):
    assert all(Q.run(x, 1, 4, 0.0, q["cmd"], "W11") == 3 for x in "YXSRQ")
    assert Q.run("Y", 1, 4, 0.0, q["cmd"], "W10") == 0 and Q.run("Z", 1, 4, 0.0, q["cmd"], "W10") == 3
    assert all(Q.run(x, 1, 4, 0.0, q["cmd"], "W8") == 0 for x in "STUV")
    assert Q.run("A", 1, 4, 0.0, q["cmd"], "W11") == 0      # команды W1 очередь принимает при любой волне — прежнее поведение


def test_a_frozen_allows_w11_line_in_current_file():
    import test_s18_wq_ver as V
    raw = (V.ROOT / V.W2).read_text(encoding="utf-8")
    assert '"W11": "Z"' in raw      # строка волны на месте (иначе тест слеп); допуск — правило a_frozen из W7
    V.a_frozen(texts={V.W2: raw.encode("utf-8")})


def test_zz_real_files_untouched_by_this_module():
    assert _real_state() == REAL0
