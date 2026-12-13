"""W12-INFRA-T: волна W12 (команды AG, ME, RK — идентификаторы из двух букв) в обобщённых `w1_reg` / `w1_guard` / `w1_queue` / `w1_eval_cfg` (таблица `WAVE_TEAMS`: значение W12 — кортеж, у прежних волн — строки букв).
Условный план `W12-N:` в tmp_path (боевого плана ещё нет), база — ключи `S.W11.*` (1045 / 3795), ключи `S.W12.<id>.registered`; резерв и rmax — по сумме всех `S.W12.*`.
Главный класс ошибок: идентификатор ищется как подстрока (`"G" in "AGMERK"`) — волна и каталог команды определяются неверно; сравнение обязано быть точным. Волна — глобальное состояние: фикстура возвращает W1 (№ 43/52).
Подмены — monkeypatch; модули — боевые или копии из `W1_MUT_DIR`. Реальная регистрация W12 не запускается; последний тест сверяет sha боевых CHECKPOINT / ALL_TRIALS и документов W1…W11 с моментом импорта."""
import hashlib
import importlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import pytest
from w1_reg_common import RG, chk, dump, reg, rewrite_reg, sha, snap, team as _team
from w1_reg_common import world as w1world

LINE12 = "W12-N: base_n=1045 base_nw=3795 res=8 res_w=16 rmax=3"
N12, NW12 = 1045 + 8, 3795 + 16
IDS = ("AG", "ME", "RK", "CL")
ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    d = os.environ.get("W1_MUT_DIR")
    if d and (Path(d) / (name + ".py")).exists():
        spec = importlib.util.spec_from_file_location(name + "_w12t", Path(d) / (name + ".py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    return importlib.import_module("models_v2.s18." + name)


G, Q = _load("w1_guard"), _load("w1_queue")


def _real_state():
    fs = [Path(RG.CKPT), Path(RG.TRIALS)] + [p for w in range(1, 12) for p in sorted((ROOT / ("docs/otchety/harj_struct/W%d" % w)).rglob("*")) if p.is_file()]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in fs if p.exists()}


REAL0 = _real_state()


@pytest.fixture(autouse=True)
def _wave_isolation():
    assert RG.WAVE[0] == "W1" and G.WAVE[0] == "W1", "волна протекла из предыдущего теста (№ 43/52)"
    yield
    RG.use_wave("W1")
    G.WAVE[0] = "W1"


def plan(tmp, text=None):
    p = tmp / "W12_STAT_PLAN.md"
    p.write_text(LINE12 + "\n" if text is None else text, encoding="utf-8")
    return p


def world(tmp, extra=None, w11=True):
    w = w1world(tmp)
    base = {"S.W1.A.registered": dict(n=933, n_wide=3571, rows=1), "S.W9.X.registered": dict(n=1040, n_wide=3785, rows=2), "S.W10.Y.registered": dict(n=1043, n_wide=3791, rows=3), "plain": {"x": 1}}
    if w11:
        base["S.W11.Z.registered"] = dict(n=1045, n_wide=3795, rows=2)      # база W12 — N волны W11
        base["S.W11.Z.eval"] = {"boot": 10000, "boot_seed": 0, "n_rows": 7}      # ключ оценки (без n): в базу не входит
    w["ckpt"].write_text(dump({**base, **(extra or {})}), encoding="utf-8")
    return w


def team12(w, x="AG", ids=None):
    kw = _team(w, x, ids or [x + "0"])
    rewrite_reg(kw, lambda m: [r.update(role="main" if i == 0 else "ctrl") for i, r in enumerate(m["rows"])])
    return kw


# ---- таблица, идентификаторы, точное сравнение ----

def test_wave_cfg_and_table():
    W = RG.W2
    assert W.WAVE_TEAMS["W12"] == IDS and W.WAVE_TEAMS["W11"] == "Z" and W.wave_cfg("W12")[0] == IDS
    assert W.wave_cfg("W12")[3].name == "W12_STAT_PLAN.md" and W.wave_cfg("W12")[2].name == "W12" and W.wave_cfg("W12")[1].name == "W12"
    assert W.PREV["W12"] == "S.W11." and W.PREV["W11"] == "S.W10."
    assert W.LATER_TEAMS == tuple("KLMNOPQRSTUVXYZ") + IDS + tuple(W.WAVE_TEAMS["W13"]) + tuple(W.WAVE_TEAMS["W14"])      # прежняя часть побитно, идентификаторы W12, W13 и W14 — целиком (не разбиты на буквы)


def all_ids():
    W = RG.W2
    return list("ABCDEF") + [i for t in W.WAVE_TEAMS.values() for i in tuple(t)]


def test_ids_globally_unique_exact_and_not_substrings_of_old_values():
    ids = all_ids()
    assert len(ids) == len(set(ids)), "идентификатор команды повторяется в разных волнах"
    old = [t for w, t in RG.W2.WAVE_TEAMS.items() if isinstance(t, str)] + ["ABCDEF"]
    assert all(len(i) == 2 and i.isalpha() and i.isupper() for i in IDS)
    assert not [(i, s) for i in IDS for s in old if i in s], "идентификатор W12 — подстрока значения прежней волны (очередь и `team in WAVE_TEAMS.get(..)` приняли бы чужую команду)"
    assert not [(a, b) for a in IDS for b in ids if a != b and ("w%s_" % a.lower()).startswith("w%s_" % b.lower())]


def test_module_prefixes_resolve_to_at_most_one_team():
    """Каждый модуль `models_v2/s18/w*_*.py` принадлежит не более чем одной команде (префикс `w<id>_`); у W12 префиксы wag_, wme_, wrk_ не пересекаются ни с одним существующим модулем."""
    ids = set(all_ids())
    names = [p.name for p in (ROOT / "models_v2/s18").glob("w*_*.py")]
    assert not [n for n in names if len({i for i in ids if n.startswith("w%s_" % i.lower())}) > 1]
    assert not [n for n in names if any(n.startswith("w%s_" % i.lower()) for i in IDS) and any(n.startswith("w%s_" % i.lower()) for i in ids if i not in IDS)]


INFRA_GROUPS = {"w1", "w6dx", "w8x", "w9dx", "w10x", "w11x", "w12dx"}      # префиксы модулей инфраструктуры и диагностик (не команды): `w1_*`, `w6dx*` …


def test_id_prefixes_do_not_collide_with_infra_groups():
    cur = tuple(RG.W2.WAVE_TEAMS["W12"])      # из таблицы волн (не из константы теста): подмена идентификатора в таблице должна ловиться
    assert not [i for i in cur if "w" + i.lower() in INFRA_GROUPS or any(g.startswith("w%s_" % i.lower()) for g in INFRA_GROUPS)]
    names = [p.name for p in (ROOT / "models_v2/s18").glob("w*_*.py")]
    assert not [i for i in cur if i not in IDS and any(n.startswith("w%s_" % i.lower()) for n in names)], "префикс идентификатора W12 совпал с модулями существующей команды"
    groups = {n.split("_")[0] for n in names}
    assert not [g for g in groups if g in {"w" + i.lower() for i in cur} and g in INFRA_GROUPS]


def test_list_wave_exact_for_old_teams_and_new_ids():
    f = RG.W2._list_wave
    assert [f(x) for x in IDS] == [True] * 4
    assert all(f(x) is False for x in "ABCDEFGHIJKLMN") and all(f(x) is True for x in "OPQRSTUVXYZ")
    assert f("C") is False and f("L") is False and f("CL") is True and f("LC") is False      # «C» (W1) и «L» (W3) не находят «CL»
    assert f("A") is False and f("E") is False and f("GM") is False and f("ER") is False and f("") is False and f("ag") is False


def test_guard_own_is_exact():
    own = G._own
    assert own("AG", "data/regen/harj_struct/W12/AG/x.parquet") and own("AG", "scratchpad/w12/ag/x")
    assert not own("AG", "data/regen/harj_struct/W12/ME/x.parquet") and not own("AG", "data/regen/harj_struct/W12/A/x.parquet")
    assert own("C", "data/regen/harj_struct/W1/C/x.parquet") and not own("C", "data/regen/harj_struct/W12/CL/x.parquet") and own("CL", "data/regen/harj_struct/W12/CL/x.parquet")
    assert own("E", "data/regen/harj_struct/W1/E/x.parquet") and own("A", "scratchpad/w1/a/x") and own("G", "data/regen/harj_struct/W2/G/x") and own("Z", "W11/Z/x")
    assert not own("E", "data/regen/harj_struct/W12/ME/x.parquet")


# ---- регистрация ----

def test_known_answer_n_from_w12_line_key_and_plan_sha(tmp_path):
    p = plan(tmp_path)
    RG.use_wave("W12", p)
    assert RG.WAVE[0] == "W12" and RG.TEAMS == IDS and RG.key_of("AG") == "S.W12.AG.registered"
    kw = team12(world(tmp_path), "AG")
    assert reg(kw) == 1
    k = json.loads(kw["ckpt"].read_text(encoding="utf-8"))["S.W12.AG.registered"]
    assert (k["n"], k["n_wide"], k["n_base"], k["n_wide_base"], k["rows"]) == (N12, NW12, 1045, 3795, 1) and k["plan_sha256"] == sha(p) and chk(kw) == []


def test_three_teams_share_reserve_and_n_is_base_plus_res(tmp_path):
    RG.use_wave("W12", plan(tmp_path))
    w = world(tmp_path)
    for x, n in (("AG", 2), ("ME", 3), ("RK", 1), ("CL", 2)):      # 2 + 3 + 1 + 2 = res 8
        kw = team12(w, x, ["%s%d" % (x, i) for i in range(n)])
        assert reg(kw) == n and chk(kw) == []
    cp = json.loads(w["ckpt"].read_text(encoding="utf-8"))
    assert all((cp["S.W12.%s.registered" % x]["n"], cp["S.W12.%s.registered" % x]["n_wide"]) == (N12, NW12) for x in IDS)
    kw = team12(w, "AG", ["AGx"])
    with pytest.raises(SystemExit):
        reg(kw)      # повторная регистрация — отказ (ключ уже есть)


@pytest.mark.parametrize("rows,used,ok", [(3, 0, True), (4, 0, False), (3, 5, True), (3, 6, False)])
def test_rmax_3_and_reserve_6_sum_over_all_s_w12(tmp_path, rows, used, ok):
    RG.use_wave("W12", plan(tmp_path))
    extra = {"S.W12.ME.registered": dict(n=N12, n_wide=NW12, rows=used)} if used else None
    kw = team12(world(tmp_path, extra=extra), "AG", ["AG%d" % i for i in range(rows)])
    before = snap(kw)
    if ok:
        reg(kw)
        return
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


@pytest.mark.parametrize("name", ["no_w11_key", "w10_keys_only", "w11_key_n_1043", "w11_key_wide_wrong", "other_key_above_base"])
def test_base_of_w12_is_s_w11_keys(tmp_path, name):
    RG.use_wave("W12", plan(tmp_path))
    w = world(tmp_path, w11=name != "no_w11_key")
    cp = json.loads(w["ckpt"].read_text(encoding="utf-8"))
    if name == "w10_keys_only":      # при базе «не из S.W11.*» (мутант) регистрация прошла бы: ключи S.W10.* уже равны базе
        cp.pop("S.W11.Z.registered")
        cp["S.W10.Y.registered"] = dict(n=1045, n_wide=3795, rows=3)
    cp.update({"w11_key_n_1043": {"S.W11.Z.registered": dict(n=1043, n_wide=3795, rows=2)}, "w11_key_wide_wrong": {"S.W11.Z.registered": dict(n=1045, n_wide=3791, rows=2)},
               "other_key_above_base": {"S.AA.registered": dict(n=1100, n_wide=3000)}}.get(name, {}))
    w["ckpt"].write_text(dump(cp), encoding="utf-8")
    kw = team12(w, "AG")
    before = snap(kw)
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


@pytest.mark.parametrize("text", [None, "# нет\n", "W11-N: base_n=1045 base_nw=3795 res=8 res_w=16 rmax=3\n", "W12-N: base_n=1045 base_nw=3795 res=8 res_w=16\n", "W12-N: base_n=1045 base_nw=3795 res=2 res_w=4 rmax=3\n"])
def test_w12_plan_without_valid_line_refuses_and_wave_stays(tmp_path, text):
    p = tmp_path / "W12_STAT_PLAN.md"
    if text is not None:
        p.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit):
        RG.use_wave("W12", p)
    assert RG.WAVE[0] == "W1" and RG.TEAMS == tuple("ABCDEF")


def test_unknown_wave_w13_refused(tmp_path):
    with pytest.raises(SystemExit):
        RG.use_wave("W15", plan(tmp_path, LINE12 + "\nW15-N: base_n=1051 base_nw=3807 res=2 res_w=4 rmax=2\n"))
    assert RG.WAVE[0] == "W1"


@pytest.mark.parametrize("other", ["A", "G", "E", "Z", "M", "K", "R", "GM", "ag", "AGX", "W"])
def test_foreign_and_substring_ids_refused_in_w12(tmp_path, other):
    """Одиночные буквы прежних волн, подстроки «AGMERK» и нижний регистр — не команды W12 (отказ до записи)."""
    w = world(tmp_path)
    o = _team(w, other, [other + "0"])
    RG.use_wave("W12", plan(tmp_path))
    before = snap(o)
    with pytest.raises(SystemExit):
        reg(o)
    assert snap(o) == before


def test_w12_ids_refused_in_other_waves(tmp_path):
    w = world(tmp_path)
    for x in IDS:
        kw = team12(w, x)
        with pytest.raises(SystemExit):
            reg(kw)      # W1
    for wave, line in (("W11", "W11-N: base_n=1043 base_nw=3791 res=2 res_w=4 rmax=2\n"), ("W2", "W2-N: base_n=933 base_nw=3571 res=48 res_w=96 rmax=12\n")):
        p = tmp_path / ("%s_STAT_PLAN.md" % wave)
        p.write_text(line, encoding="utf-8")
        RG.use_wave(wave, p)
        for x in IDS:
            with pytest.raises(SystemExit):
                reg(team12(w, x))
        RG.use_wave("W1")


def test_w12_manifest_is_a_list_wave_without_factorial_plan(tmp_path):
    """AG/ME/RK — волна ≥ W4: списковые поля base/vs допустимы, факторный план (cell) и refit — нет."""
    RG.use_wave("W12", plan(tmp_path))
    w = world(tmp_path)
    ok = _team(w, "AG", ["AG-1", "AG-2"])
    rewrite_reg(ok, lambda m: [r.update(role=ro, **ex) for r, (ro, ex) in zip(m["rows"], (("main", {}), ("var", {"base": ["S-RCK", "W1-A"]})))])
    assert reg(ok) == 2
    bad = _team(w, "ME", ["ME-1", "ME-2"])
    rewrite_reg(bad, lambda m: [r.update(role=ro, **ex) for r, (ro, ex) in zip(m["rows"], (("main", {"cell": "11"}), ("fac", {"cell": "10"})))])
    with pytest.raises(SystemExit):
        reg(bad)
    refit = _team(w, "RK", ["RK-1"])
    rewrite_reg(refit, lambda m: [r.update(role="main", refit="S-RCK") for r in m["rows"]])
    with pytest.raises(SystemExit):
        reg(refit)


def _eval_world():
    import models_v2.s18.w1_eval_cfg as C
    import models_v2.s18.w1_eval_ids as I
    t11 = (ROOT / "docs/otchety/harj_struct/W11/W11_STAT_PLAN.md").read_text(encoding="utf-8")
    mach = "\n".join(re.sub(r"^W11-", "W12-", ln) for ln in t11.splitlines() if ln.startswith("W11-"))
    return C, I, t11, re.sub(r"^W12-N:.*$", LINE12, mach, flags=re.M), C.wave_of("W11")


def _teams_line(mach, text):
    return re.sub(r"^W12-TEAMS:.*$", "W12-TEAMS: " + text, mach, flags=re.M)


def _bad_ids_refused(C, mach, prev):
    for bad in ("AGX", "ag", "A1", "AG AG", "AG  ME RK X1", "", "A-G"):
        with pytest.raises(SystemExit):
            C.plan_wave("W12", _teams_line(mach, bad), prev)
    with pytest.raises(SystemExit):
        C.plan_wave("W12", _teams_line(mach, "AG ME RK CL") + "\nW12-TEAMS: AG\n", prev)      # две строки TEAMS
    with pytest.raises(SystemExit):
        C.plan_wave("W12", re.sub(r"^(W12-SAVED:.*)$", r"\1 AG=data/x.parquet:0.2", _teams_line(mach, "AG ME RK CL"), flags=re.M), prev)      # сохранённый ряд с именем команды


def test_eval_plan_wave_accepts_two_letter_ids_and_rejects_bad_ones():
    C, I, t11, mach, prev = _eval_world()
    assert (prev.n, prev.nw) == (1045, 3795)
    with pytest.raises(SystemExit):
        I.ORIG("W12", _teams_line(mach, "AG ME RK CL"), prev)      # прежний разбор двухбуквенные не принимает (поэтому и нужен w1_eval_ids)
    w = C.plan_wave("W12", _teams_line(mach, "AG ME RK CL"), prev)
    assert w.teams == IDS and (w.n_base, w.nw_base, w.n, w.nw, w.rmax) == (1045, 3795, N12, NW12, 3)
    w1 = C.plan_wave("W12", _teams_line(mach, "AG A"), prev)      # смесь 1 и 2 букв
    assert w1.teams == ("AG", "A")
    _bad_ids_refused(C, mach, prev)
    with pytest.raises(SystemExit):
        C.team("G", w)
    assert C.team("ME", w) == "ME" and C.reg_key("RK", w) == "S.W12.RK.registered" and C.eval_key("AG", w) == "S.W12.AG.eval"


def test_eval_plan_wave_single_letter_waves_unchanged():
    """Волны из одиночных букв разбираются прежним `plan_wave` (результат совпадает по всем полям)."""
    C, I, t11, mach, prev = _eval_world()
    w10 = C.wave_of("W10")
    a, b = C.plan_wave("W11", t11, w10), I.ORIG("W11", t11, w10)
    assert a.teams == b.teams == ("Z",) and [getattr(a, k) for k in ("n_base", "nw_base", "n", "nw", "rmax", "res", "res_w", "m_wave", "saved", "srck_ref")] == [getattr(b, k) for k in ("n_base", "nw_base", "n", "nw", "rmax", "res", "res_w", "m_wave", "saved", "srck_ref")]


def test_mutation_eval_ids_three_letters_allowed_is_caught(monkeypatch):
    C, I, t11, mach, prev = _eval_world()
    monkeypatch.setattr(I, "ID", re.compile(r"[A-Z]+"))
    with pytest.raises(BaseException):      # мутант принимает «AGX» (pytest.raises из набора отказов не срабатывает → Failed)
        _bad_ids_refused(C, mach, prev)


EVAL_CFG_SHA = "c6642019bc535ed629c989efae266a54f79c7c8293fdba763f6f32d2b5885350"      # sha256 `w1_eval_cfg.py` на 17.11.2026 16:15 (до W12-INFRA)


def test_w1_eval_cfg_bytes_are_frozen():
    """`w1_eval_cfg.py` входит в CODE выходов W5 (`wp_full`), W6 (`wq_full`), W6_DX (`w6dx`) и в DEPS `w12dx`: шапки выходов хранят sha кода — любая правка файла делает их устаревшими
    (найдено 17.11: правка `len(t) == 1` → 5 красных `test_s18_w6dx_real`). Идентификаторы из двух букв добавляет `w1_eval_ids` без правки cfg."""
    assert hashlib.sha256((ROOT / "models_v2/s18/w1_eval_cfg.py").read_bytes()).hexdigest() == EVAL_CFG_SHA


def test_team_modules_that_use_eval_cfg_import_eval_ids():
    """Модуль команды W12, обращающийся к `w1_eval_cfg` (волна → разбор плана), обязан импортировать `w1_eval_ids` (или `w1_eval`) до этого: иначе `wave_of("W12")` отказывает по длине идентификатора."""
    bad = []
    for p in sorted((ROOT / "models_v2/s18").glob("w*_*.py")):
        if p.name.startswith(("wag_", "wme_", "wrk_")):
            t = p.read_text(encoding="utf-8")
            if "w1_eval_cfg" in t and "w1_eval_ids" not in t and not re.search(r"import w1_eval\b|s18\.w1_eval\b|import w1_eval as", t):
                bad.append(p.name)
    assert not bad, bad


# ---- охрана (guard) ----

@pytest.fixture
def guarded(tmp_path, monkeypatch):
    t = tmp_path
    for w in ["W%d" % i for i in range(1, 13)]:
        (t / "data/regen/harj_struct" / w / "x").mkdir(parents=True)
        (t / "data/regen/harj_struct" / w / "x" / "r.parquet").write_bytes(w.encode())
        (t / "docs/otchety/harj_struct" / w).mkdir(parents=True)
        (t / "docs/otchety/harj_struct" / w / "SUMMARY.csv").write_text(w)
    (t / "models_v2/s18").mkdir(parents=True)
    for m in ("w1_eval", "wa_core", "wo_core", "wp_core", "wq_core", "wr_core", "ws_core", "wt_core", "wu_core", "wv_core", "wx_core", "wy_core", "wz_core", "wag_free", "wme_free", "wrk_free"):
        (t / "models_v2/s18" / (m + ".py")).write_text("x = 1\n")
    for a, v in (("ROOT", t), ("H", t / "data/regen"), ("DIRS", []), ("FILES", [])):
        monkeypatch.setattr(G, a, v)
    return t


def _check_w12(s):
    res = lambda w: "data/regen/harj_struct/%s/x/r.parquet" % w
    doc = lambda w: "docs/otchety/harj_struct/%s/SUMMARY.csv" % w
    assert all(res("W%d" % i) in s and doc("W%d" % i) in s for i in range(1, 12)) and res("W12") not in s and doc("W12") not in s
    assert all("models_v2/s18/w%s_core.py" % m in s for m in "opqrstuvxyz") and not any("models_v2/s18/w%s_free.py" % m in s for m in ("ag", "me", "rk"))


def test_snapshot_w12_guards_w1_to_w11_incl_wz_but_not_own_wave(guarded):
    G.WAVE[0] = "W12"
    _check_w12(set(G.snapshot()))


def test_snapshot_w13_guards_w12_modules_by_id_prefix(guarded):
    ws, mods = G._earlier("W13")      # W13 не подключена: охрана «следующей волны» считается по таблице и включит wag_/wme_/wrk_ после её появления
    assert "W12" in " ".join(str(d) for d in ws) and {"wag_", "wme_", "wrk_"} <= set(mods) and "wz_" in mods


def test_mutation_earlier_le_instead_of_lt_is_caught(guarded, monkeypatch):
    def earlier_le(wave):
        k = int(wave[1:])
        ws = ["W1"] + [w for w in G.WAVE_TEAMS if int(w[1:]) <= k]       # мутант: `<` → `<=`
        mods = tuple(p for w in ws for p in (G.W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in G.WAVE_TEAMS[w])))
        return [d for w in ws for d in (G.H / "harj_struct" / w, G.ROOT / "docs/otchety/harj_struct" / w)], mods
    monkeypatch.setattr(G, "_earlier", earlier_le)
    G.WAVE[0] = "W12"
    with pytest.raises(AssertionError):
        _check_w12(set(G.snapshot()))


@pytest.mark.parametrize("what", [str(i) for i in range(1, 12)])
def test_compare_w12_catches_changes_in_w1_to_w11_but_not_own_dir(guarded, what):
    G.WAVE[0] = "W12"
    s = G.snapshot()
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what)).write_bytes(b"zz")
    assert G.compare(s, G.snapshot()) != []
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what)).write_bytes(("W" + what).encode())
    (guarded / "data/regen/harj_struct/W12/x/r.parquet").write_bytes(b"own")
    assert G.compare(s, G.snapshot()) == []


@pytest.mark.parametrize("mod,caught", [("wq_core", True), ("wy_core", True), ("wz_core", True), ("wag_free", False), ("wme_free", False), ("wrk_free", False)])
def test_compare_w12_catches_change_in_wq_wz_modules_not_w12_ids(guarded, mod, caught):
    G.WAVE[0] = "W12"
    s = G.snapshot()
    (guarded / "models_v2/s18" / (mod + ".py")).write_text("x = 2\n")
    assert bool(G.compare(s, G.snapshot())) is caught


def test_guard_team_scan_main_and_foreign_import(tmp_path, capsys):
    for x in IDS + ("ag",):
        assert G.main(["--wave", "W12", "--team", x]) in (0, 1) and capsys.readouterr().out.startswith("team %s:" % x.upper())
    for wave in ("W1", "W11"):
        for x in IDS:
            assert G.main(["--wave", wave, "--team", x]) == 1 and "∉" in capsys.readouterr().out
    for x in ("A", "G", "E", "M", "Z", "GM", "AGX", "R"):
        assert G.main(["--wave", "W12", "--team", x]) == 1 and "∉ AG…CL" in capsys.readouterr().out
    assert G.main(["--wave", "W15"]) == 2
    d = tmp_path / "models_v2/s18"
    d.mkdir(parents=True)
    f = d / "wag_m.py"
    f.write_text("from models_v2.s18 import wag_core\nfrom models_v2.s18 import wm_core\nfrom models_v2.s18 import wmeta_util\nfrom models_v2.s18 import wz_core\n", encoding="utf-8")
    assert G.team_scan("AG", root=tmp_path) == []        # своя команда, чужая волна (wm_ — команда M волны W3), не-командный модуль wmeta_ — не нарушения
    for mod in ("wme_core", "wrk_x"):
        f.write_text("from models_v2.s18 import %s\n" % mod, encoding="utf-8")
        assert len(G.team_scan("AG", root=tmp_path)) == 1, mod
        f.write_text("import models_v2.s18.%s as m\n" % mod, encoding="utf-8")
        assert len(G.team_scan("AG", root=tmp_path)) == 1, mod
    f.write_text('def f(df):\n    df.to_parquet("data/regen/harj_struct/W12/AG/x.parquet")\n', encoding="utf-8")
    assert G.team_scan("AG", root=tmp_path) == []
    for w in ("W12/ME", "W12/A", "W11/Z", "W6/Q"):
        f.write_text('def f(df):\n    df.to_parquet("data/regen/harj_struct/%s/x.parquet")\n' % w, encoding="utf-8")
        assert G.team_scan("AG", root=tmp_path) != [], w


# ---- очередь ----

@pytest.fixture
def q(tmp_path, monkeypatch):
    base = tmp_path / "W1"
    for a, v in (("BASE", base), ("LOG", base / "queue.log"), ("SLOTS", base / ".slots"), ("ROOT", tmp_path)):
        monkeypatch.setattr(Q, a, v)
    monkeypatch.setattr(Q, "refuse_reason", lambda path=None: "")
    return dict(cmd=[sys.executable, "-c", "pass"])


def test_queue_w12_ids_only_with_wave_w12(q):
    assert all(Q.run(x, 1, 4, 0.0, q["cmd"], w) == 3 for x in IDS for w in ("W1", "W2", "W10", "W11", "W13"))
    assert all(Q.run(x, 1, 4, 0.0, q["cmd"], "W12") == 0 for x in IDS) and all(("\t%s\t" % x) in Q.LOG.read_text(encoding="utf-8") for x in IDS)
    assert Q.main(["run", "--team", "ME", "--threads", "1", "--wave", "W12", "--"] + q["cmd"]) == 0
    assert Q.main(["run", "--team", "ME", "--threads", "1", "--"] + q["cmd"]) == 3


def test_queue_substrings_and_old_teams_refused_in_w12(q):
    """Точное сравнение: «GM», «ER», «MER» — подстроки «AGMERK», «G», «K», «Z» — команды других волн: отказ; «A» (команда W1) очередь принимает при любой волне — прежнее поведение."""
    assert all(Q.run(x, 1, 4, 0.0, q["cmd"], "W12") == 3 for x in ("G", "K", "R", "Z", "M", "L", "GM", "ER", "MER", "AGM", "X", "ag"))
    assert Q.run("A", 1, 4, 0.0, q["cmd"], "W12") == 0
    assert all(Q.run(x, 1, 4, 0.0, q["cmd"], "W11") == 3 for x in ("GM", "ER"))


# ---- заморозка допусков ----

def test_a_frozen_allows_w12_line_and_infra_patches_in_current_file():
    import test_s18_wq_ver as V
    raw = (V.ROOT / V.W2).read_text(encoding="utf-8")
    assert '"W12": ("AG", "ME", "RK", "CL")' in raw      # строка волны на месте (иначе тест слеп)
    V.a_frozen(texts={V.W2: raw.encode("utf-8")})
    g = (V.ROOT / V.GUARD).read_text(encoding="utf-8")
    assert all(new in g for _, new in V.PATCHES[V.GUARD])
    h = lambda b: hashlib.sha256(b).hexdigest()
    assert V.frozen_ok(V.GUARD, g.encode("utf-8"), h(V.undo_patches(g.encode("utf-8"), V.GUARD)))
    assert not V.frozen_ok(V.GUARD, (g + "# x\n").encode("utf-8"), h(V.undo_patches(g.encode("utf-8"), V.GUARD)))      # любая иная правка guard — красный


def test_zz_real_files_untouched_by_this_module():
    assert _real_state() == REAL0
