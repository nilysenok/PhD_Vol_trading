"""W13-INFRA-T: волна W13 (команда GT — идентификатор из двух букв; значение в таблице волн — кортеж из одного элемента `("GT",)`) в обобщённых `w1_reg` / `w1_guard` / `w1_queue` / `w1_eval_cfg`.
Условный план `W13-N:` в tmp_path (резерв 1 и rmax 1; условный план res = 3, rmax = 1 — чтобы rmax отличался от резерва), база — ключи `S.W12.*` (1059 / 3850), ключи `S.W13.GT.registered`; боевой план — только тест `real_plan`.
Главные классы ошибок: идентификатор GT — подстрока / префикс команды G (W2) или модулей `wg_*`; сравнение обязано быть точным. Волна — глобальное состояние: фикстура возвращает W1 (№ 43/52).
Подмены — monkeypatch; модули — боевые или копии из `W1_MUT_DIR`. Реальная регистрация W13 не запускается; последний тест сверяет sha боевых CHECKPOINT / ALL_TRIALS и документов W1…W12 с моментом импорта."""
import fnmatch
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

LINE13 = "W13-N: base_n=1059 base_nw=3850 res=1 res_w=11 rmax=1"
LINE13_C = "W13-N: base_n=1059 base_nw=3850 res=3 res_w=7 rmax=1"      # условный: rmax ≠ резерв
N13, NW13 = 1059 + 1, 3850 + 11
IDS = ("GT",)
OLD_IDS = ("AG", "ME", "RK", "CL")
ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    d = os.environ.get("W1_MUT_DIR")
    if d and (Path(d) / (name + ".py")).exists():
        spec = importlib.util.spec_from_file_location(name + "_w13t", Path(d) / (name + ".py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    return importlib.import_module("models_v2.s18." + name)


G, Q = _load("w1_guard"), _load("w1_queue")


def _real_state():
    fs = [Path(RG.CKPT), Path(RG.TRIALS)] + [p for w in range(1, 13) for p in sorted((ROOT / ("docs/otchety/harj_struct/W%d" % w)).rglob("*")) if p.is_file()]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in fs if p.exists()}


REAL0 = _real_state()


@pytest.fixture(autouse=True)
def _wave_isolation():
    assert RG.WAVE[0] == "W1" and G.WAVE[0] == "W1", "волна протекла из предыдущего теста (№ 43/52)"
    yield
    RG.use_wave("W1")
    G.WAVE[0] = "W1"


def plan(tmp, text=None):
    p = tmp / "W13_STAT_PLAN.md"
    p.write_text(LINE13 + "\n" if text is None else text, encoding="utf-8")
    return p


def world(tmp, extra=None, w12=True):
    w = w1world(tmp)
    base = {"S.W1.A.registered": dict(n=933, n_wide=3571, rows=1), "S.W10.Y.registered": dict(n=1043, n_wide=3791, rows=3), "S.W11.Z.registered": dict(n=1045, n_wide=3795, rows=2), "plain": {"x": 1}}
    if w12:
        base.update({"S.W12.AG.registered": dict(n=1059, n_wide=3850, rows=4), "S.W12.ME.registered": dict(n=1059, n_wide=3850, rows=3), "S.W12.CL.registered": dict(n=1059, n_wide=3850, rows=2),
                     "S.W12.AG.eval": {"boot": 10000, "boot_seed": 0, "n_rows": 7}})      # RK не регистрировался (как в боевом CHECKPOINT); ключ оценки без n — в базу не входит
    w["ckpt"].write_text(dump({**base, **(extra or {})}), encoding="utf-8")
    return w


def team13(w, x="GT", ids=None):
    kw = _team(w, x, ids or ["W13-" + x + "1"])
    rewrite_reg(kw, lambda m: [r.update(role="main" if i == 0 else "ctrl") for i, r in enumerate(m["rows"])])
    return kw


# ---- таблица, идентификатор, точное сравнение ----

def test_wave_cfg_and_table():
    W = RG.W2
    assert W.WAVE_TEAMS["W13"] == IDS and W.WAVE_TEAMS["W12"] == OLD_IDS and W.WAVE_TEAMS["W2"] == "GHIJ" and W.wave_cfg("W13")[0] == IDS
    assert W.wave_cfg("W13")[3].name == "W13_STAT_PLAN.md" and W.wave_cfg("W13")[2].name == "W13" and W.wave_cfg("W13")[1].name == "W13"
    assert W.PREV["W13"] == "S.W12." and W.PREV["W12"] == "S.W11."
    assert W.LATER_TEAMS == tuple("KLMNOPQRSTUVXYZ") + OLD_IDS + IDS + tuple(W.WAVE_TEAMS["W14"])      # идентификаторы GT и IT — целиком, не разбиты на буквы «G», «T», «I»


def all_ids():
    W = RG.W2
    return list("ABCDEF") + [i for t in W.WAVE_TEAMS.values() for i in tuple(t)]


def test_gt_not_a_substring_or_prefix_of_other_teams_and_modules():
    """Конфликт с командой G (W2): «G» — подстрока «GT», префикс `wg_` ≠ префиксу `wgt_`; «T» (W8) — подстрока «GT»; скан команды G не подхватывает `wgt_*`."""
    ids = all_ids()
    assert len(ids) == len(set(ids)), "идентификатор команды повторяется в разных волнах"
    old = [t for w, t in RG.W2.WAVE_TEAMS.items() if isinstance(t, str)] + ["ABCDEF"]
    assert all(len(i) == 2 and i.isalpha() and i.isupper() for i in IDS)
    assert not [(i, s) for i in IDS for s in old if i in s], "идентификатор W13 — подстрока значения прежней волны (очередь и `team in WAVE_TEAMS.get(..)` приняли бы чужую команду)"
    assert not [(a, b) for a in IDS for b in ids if a != b and (("w%s_" % a.lower()).startswith("w%s_" % b.lower()) or ("w%s_" % b.lower()).startswith("w%s_" % a.lower()))]
    assert fnmatch.fnmatch("wgt_core.py", "wgt_*.py") and not fnmatch.fnmatch("wgt_core.py", "wg_*.py") and not fnmatch.fnmatch("wg_core.py", "wgt_*.py")


def test_module_prefixes_resolve_to_at_most_one_team():
    ids = set(all_ids())
    names = [p.name for p in (ROOT / "models_v2/s18").glob("w*_*.py")]
    assert not [n for n in names if len({i for i in ids if n.startswith("w%s_" % i.lower())}) > 1]
    assert not [n for n in names if any(n.startswith("w%s_" % i.lower()) for i in IDS) and any(n.startswith("w%s_" % i.lower()) for i in ids if i not in IDS)]


INFRA_GROUPS = {"w1", "w6dx", "w8x", "w9dx", "w10x", "w11x", "w12dx"}      # префиксы модулей инфраструктуры и диагностик (не команды)


def test_id_prefix_does_not_collide_with_infra_groups():
    cur = tuple(RG.W2.WAVE_TEAMS["W13"])      # из таблицы волн (не из константы теста): подмена идентификатора в таблице должна ловиться
    assert not [i for i in cur if "w" + i.lower() in INFRA_GROUPS or any(g.startswith("w%s_" % i.lower()) for g in INFRA_GROUPS)]
    names = [p.name for p in (ROOT / "models_v2/s18").glob("w*_*.py")]
    assert not [i for i in cur if i not in IDS and any(n.startswith("w%s_" % i.lower()) for n in names)], "префикс идентификатора W13 совпал с модулями существующей команды"


def test_list_wave_exact_for_old_teams_and_new_id():
    f = RG.W2._list_wave
    assert f("GT") is True and f("G") is False and f("T") is True and f("AG") is True      # «G» (W2) и «T» (W8) не находят «GT» и не путаются с ним
    assert f("GTT") is False and f("TG") is False and f("gt") is False and f("") is False
    assert f("GM") is False and f("ER") is False and f("MERK") is False      # подстроки значения W12 «AGMERKCL» (список-волна) — не команды (мутант `team in "".join(t)` их принимает)


def test_guard_own_is_exact():
    own = G._own
    assert own("GT", "data/regen/harj_struct/W13/GT/x.parquet") and own("GT", "scratchpad/w13/gt/x")
    assert not own("GT", "data/regen/harj_struct/W13/G/x.parquet") and not own("GT", "data/regen/harj_struct/W12/AG/x.parquet") and not own("GT", "data/regen/harj_struct/W2/G/x")
    assert own("G", "data/regen/harj_struct/W2/G/x") and not own("G", "data/regen/harj_struct/W13/GT/x.parquet") and own("T", "data/regen/harj_struct/W8/T/x") and not own("T", "data/regen/harj_struct/W13/GT/x.parquet")


# ---- регистрация ----

def test_known_answer_n_from_w13_line_key_and_plan_sha(tmp_path):
    p = plan(tmp_path)
    RG.use_wave("W13", p)
    assert RG.WAVE[0] == "W13" and RG.TEAMS == IDS and RG.key_of("GT") == "S.W13.GT.registered"
    kw = team13(world(tmp_path))
    assert reg(kw) == 1
    k = json.loads(kw["ckpt"].read_text(encoding="utf-8"))["S.W13.GT.registered"]
    assert (k["n"], k["n_wide"], k["n_base"], k["n_wide_base"], k["rows"]) == (N13, NW13, 1059, 3850, 1) and (N13, NW13) == (1060, 3861) and k["plan_sha256"] == sha(p) and chk(kw) == []
    assert k["roles"] == {"W13-GT1": "main"} or k["roles"] == {}      # одна основная строка: роль main — значение по умолчанию


def test_check_is_by_id_not_by_position(tmp_path):
    """№ 164: после регистрации GT реестр дописывает другая команда (строка в конце ALL_TRIALS) — `check` ищет строки по id и остаётся пустым."""
    from w1_reg_common import append_row
    RG.use_wave("W13", plan(tmp_path))
    kw = team13(world(tmp_path))
    assert reg(kw) == 1 and chk(kw) == []
    append_row(kw, "W13-OTHER,имя,ф,п,зарегистрирована,19.11.2026 00:00:00\n")
    assert chk(kw) == []


@pytest.mark.parametrize("rows,used,ok", [(1, 0, True), (2, 0, False), (1, 1, False)])
def test_rmax_1_and_reserve_1_sum_over_all_s_w13(tmp_path, rows, used, ok):
    RG.use_wave("W13", plan(tmp_path))
    extra = {"S.W13.ZZ.registered": dict(n=N13, n_wide=NW13, rows=used)} if used else None
    kw = team13(world(tmp_path, extra=extra), "GT", ["W13-GT%d" % i for i in range(rows)])
    before = snap(kw)
    if ok:
        reg(kw)
        return
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before      # отказ до записи (№ 174)


@pytest.mark.parametrize("rows,ok", [(1, True), (2, False), (3, False)])
def test_rmax_independent_of_reserve_on_conditional_plan(tmp_path, rows, ok):
    """В боевом плане res = rmax = 1: rmax неотличим от резерва. Условный план res = 3, rmax = 1: две строки — отказ по rmax при свободном резерве."""
    RG.use_wave("W13", plan(tmp_path, LINE13_C + "\n"))
    kw = team13(world(tmp_path), "GT", ["W13-GT%d" % i for i in range(rows)])
    before = snap(kw)
    if ok:
        reg(kw)
        return
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


@pytest.mark.parametrize("name", ["no_w12_key", "w11_keys_only", "w12_key_n_1045", "w12_key_wide_wrong", "other_key_above_base"])
def test_base_of_w13_is_s_w12_keys(tmp_path, name):
    RG.use_wave("W13", plan(tmp_path))
    w = world(tmp_path, w12=name not in ("no_w12_key", "w11_keys_only"))
    cp = json.loads(w["ckpt"].read_text(encoding="utf-8"))
    if name == "w11_keys_only":      # при базе «не из S.W12.*» (мутант) регистрация прошла бы: ключи S.W11.* уже равны базе
        cp["S.W11.Z.registered"] = dict(n=1059, n_wide=3850, rows=2)
    cp.update({"w12_key_n_1045": {"S.W12.AG.registered": dict(n=1045, n_wide=3850, rows=4)}, "w12_key_wide_wrong": {"S.W12.AG.registered": dict(n=1059, n_wide=3791, rows=4)},
               "other_key_above_base": {"S.AA.registered": dict(n=1100, n_wide=3000)}}.get(name, {}))
    w["ckpt"].write_text(dump(cp), encoding="utf-8")
    kw = team13(w)
    before = snap(kw)
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


def test_w12_eval_key_is_not_part_of_base_and_rk_absence_is_fine(tmp_path):
    RG.use_wave("W13", plan(tmp_path))
    w = world(tmp_path)
    assert "S.W12.RK.registered" not in json.loads(w["ckpt"].read_text(encoding="utf-8")) and "S.W12.AG.eval" in json.loads(w["ckpt"].read_text(encoding="utf-8"))
    assert reg(team13(w)) == 1


@pytest.mark.parametrize("text", [None, "# нет\n", "W12-N: base_n=1059 base_nw=3850 res=1 res_w=11 rmax=1\n", "W13-N: base_n=1059 base_nw=3850 res=1 res_w=11\n", "W13-N: base_n=1059 base_nw=3850 res=1 res_w=11 rmax=2\n"])
def test_w13_plan_without_valid_line_refuses_and_wave_stays(tmp_path, text):
    p = tmp_path / "W13_STAT_PLAN.md"
    if text is not None:
        p.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit):
        RG.use_wave("W13", p)
    assert RG.WAVE[0] == "W1" and RG.TEAMS == tuple("ABCDEF")


def test_unknown_wave_w15_refused(tmp_path):
    with pytest.raises(SystemExit):
        RG.use_wave("W15", plan(tmp_path, LINE13 + "\nW15-N: base_n=1060 base_nw=3861 res=2 res_w=4 rmax=2\n"))
    assert RG.WAVE[0] == "W1"


@pytest.mark.parametrize("other", ["A", "G", "T", "E", "Z", "AG", "ME", "RK", "CL", "GTX", "gt", "TG", "W"])
def test_foreign_and_substring_ids_refused_in_w13(tmp_path, other):
    """Одиночные буквы прежних волн (в том числе «G», «T» — части «GT»), команды W12, подстроки и нижний регистр — не команды W13 (отказ до записи)."""
    w = world(tmp_path)
    o = _team(w, other, [other + "0"])
    RG.use_wave("W13", plan(tmp_path))
    before = snap(o)
    with pytest.raises(SystemExit):
        reg(o)
    assert snap(o) == before


def test_gt_refused_in_other_waves(tmp_path):
    w = world(tmp_path)
    with pytest.raises(SystemExit):
        reg(team13(w))      # W1
    for wave, line in (("W12", "W12-N: base_n=1045 base_nw=3795 res=14 res_w=55 rmax=4\n"), ("W2", "W2-N: base_n=933 base_nw=3571 res=48 res_w=96 rmax=12\n")):
        p = tmp_path / ("%s_STAT_PLAN.md" % wave)
        p.write_text(line, encoding="utf-8")
        RG.use_wave(wave, p)
        with pytest.raises(SystemExit):
            reg(team13(w))
        RG.use_wave("W1")


def test_w13_manifest_is_a_list_wave_without_factorial_plan(tmp_path):
    """GT — волна ≥ W4: списковые поля vs допустимы, факторный план (cell) и refit — нет; одна строка (main) допустима."""
    RG.use_wave("W13", plan(tmp_path, "W13-N: base_n=1059 base_nw=3850 res=3 res_w=7 rmax=2\n"))      # rmax 2: отказ — из-за cell, а не из-за числа строк
    w = world(tmp_path)
    ok = _team(w, "GT", ["W13-GT1", "W13-GT2"])
    rewrite_reg(ok, lambda m: [r.update(role=ro, **ex) for r, (ro, ex) in zip(m["rows"], (("main", {}), ("var", {"base": ["S-RCK", "W1-A"]})))])
    assert reg(ok) == 2
    w = world(tmp_path)
    bad = _team(w, "GT", ["W13-GT1", "W13-GT2"])
    rewrite_reg(bad, lambda m: [r.update(role=ro, **ex) for r, (ro, ex) in zip(m["rows"], (("main", {"cell": "11"}), ("fac", {"cell": "10"})))])
    with pytest.raises(SystemExit):
        reg(bad)
    refit = _team(w, "GT", ["W13-GT1"])
    rewrite_reg(refit, lambda m: [r.update(role="main", refit="S-RCK") for r in m["rows"]])
    with pytest.raises(SystemExit):
        reg(refit)


# ---- план и оценщик ----

def _eval_cfg():
    import models_v2.s18.w1_eval_cfg as C
    import models_v2.s18.w1_eval_ids as I
    return C, I


def test_real_plan_machine_lines_are_parsed_by_registrar_and_evaluator():
    """Боевой `W13_STAT_PLAN.md`: регистратор — N 1060 / 3861, база 1059 / 3850, rmax 1, res 1; оценщик — команда GT, четыре сохранённых канала, m волны 1."""
    assert RG.W2.plan_n(wave="W13") == (1060, 1059, 3861, 3850, 1, 1)
    C, I = _eval_cfg()
    w, prev = C.wave_of("W13"), C.wave_of("W12")
    assert (prev.n, prev.nw) == (1059, 3850) and (w.n_base, w.nw_base) == (1059, 3850)
    assert (w.n, w.nw, w.rmax, w.res, w.res_w, w.m_wave, w.srck_ref) == (1060, 3861, 1, 1, 11, 1, False) and w.teams == IDS
    assert [s[0] for s in w.saved] == ["W9-U1n", "W11-S1cA", "W12-AG1", "W12-ME1"] and [s[2] for s in w.saved] == [0.211398, 0.211198, 0.216797, 0.215898]
    assert C.team("GT", w) == "GT" and C.reg_key("GT", w) == "S.W13.GT.registered" and C.eval_key("GT", w) == "S.W13.GT.eval"
    for bad in ("G", "T", "AG", "GTX"):
        with pytest.raises(SystemExit):
            C.team(bad, w)
    assert w.v == "w13-eval-1"


def test_real_plan_saved_qlike_equals_prior_tables():
    """QLIKE сохранённых каналов (6 знаков) — из прежних таблиц W12 (`EVAL_TABLE.csv`), не из памяти."""
    C, I = _eval_cfg()
    w = C.wave_of("W13")
    want = {}
    for team, sid in (("AG", "W12-AG1"), ("ME", "W12-ME1"), ("AG", "W11-S1cA"), ("AG", "W9-U1n")):
        lines = [ln for ln in (ROOT / ("docs/otchety/harj_struct/W12/%s/EVAL_TABLE.csv" % team)).read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]
        head = lines[0].split(",")
        want[sid] = [round(float(ln.split(",")[head.index("qlike")]), 6) for ln in lines[1:] if ln.split(",")[0] == sid]
    assert {s[0]: [s[2]] for s in w.saved} == want


def test_eval_roles_refuse_single_row_team_so_gt_is_evaluated_outside_w1_eval(tmp_path):
    """Решение плана W13 разд. 10 (класс № 193): оценщик требует main + abl; у GT одна основная строка — `roles` откажет, строка H-GT1 считается модулем статистика через `a_eval_tab._row`."""
    C, I = _eval_cfg()
    reg_path = tmp_path / "REG.json"
    reg_path.write_text(json.dumps(dict(team="GT", rows=[dict(id="W13-GT1", name="n", formula="f", params="p", status="s", role="main")])), encoding="utf-8")
    k = dict(n=1060, n_base=1059, n_wide=3861, n_wide_base=3850, rows=1, ids=["W13-GT1"], roles={}, reg_sha256=sha(reg_path))
    with pytest.raises(SystemExit) as e:
        C.roles({"S.W13.GT.registered": k}, "GT", reg_path, "W13")
    assert "abl 0" in str(e.value)


def _bad_ids_refused(C, text, prev):
    for bad in ("GTX", "gt", "G1", "GT GT", "", "G-T"):
        with pytest.raises(SystemExit):
            C.plan_wave("W13", re.sub(r"^W13-TEAMS:.*$", "W13-TEAMS: " + bad, text, flags=re.M), prev)
    with pytest.raises(SystemExit):
        C.plan_wave("W13", text + "\nW13-TEAMS: GT\n", prev)      # две строки TEAMS
    with pytest.raises(SystemExit):
        C.plan_wave("W13", re.sub(r"^(W13-SAVED:.*)$", r"\1 GT=data/x.parquet:0.2", text, flags=re.M), prev)      # сохранённый ряд с именем команды


def test_eval_plan_wave_accepts_gt_and_rejects_bad_ids():
    C, I = _eval_cfg()
    text = (ROOT / "docs/otchety/harj_struct/W13/W13_STAT_PLAN.md").read_text(encoding="utf-8")
    prev = C.wave_of("W12")
    with pytest.raises(SystemExit):
        I.ORIG("W13", text, prev)      # прежний разбор двухбуквенные не принимает (поэтому и нужен w1_eval_ids)
    w = C.plan_wave("W13", text, prev)
    assert w.teams == IDS and (w.n_base, w.nw_base, w.n, w.nw, w.rmax) == (1059, 3850, 1060, 3861, 1)
    _bad_ids_refused(C, text, prev)


def test_mutation_eval_ids_three_letters_allowed_is_caught(monkeypatch):
    C, I = _eval_cfg()
    text = (ROOT / "docs/otchety/harj_struct/W13/W13_STAT_PLAN.md").read_text(encoding="utf-8")
    monkeypatch.setattr(I, "ID", re.compile(r"[A-Z]+"))
    with pytest.raises(BaseException):
        _bad_ids_refused(C, text, C.wave_of("W12"))


EVAL_CFG_SHA = "c6642019bc535ed629c989efae266a54f79c7c8293fdba763f6f32d2b5885350"      # sha256 `w1_eval_cfg.py` на 17.11.2026 (до W12-INFRA); W13 его не меняет


def test_w1_eval_cfg_and_ids_bytes_are_frozen():
    assert hashlib.sha256((ROOT / "models_v2/s18/w1_eval_cfg.py").read_bytes()).hexdigest() == EVAL_CFG_SHA


# ---- охрана (guard) ----

@pytest.fixture
def guarded(tmp_path, monkeypatch):
    t = tmp_path
    for w in ["W%d" % i for i in range(1, 14)]:
        (t / "data/regen/harj_struct" / w / "x").mkdir(parents=True)
        (t / "data/regen/harj_struct" / w / "x" / "r.parquet").write_bytes(w.encode())
        (t / "docs/otchety/harj_struct" / w).mkdir(parents=True)
        (t / "docs/otchety/harj_struct" / w / "SUMMARY.csv").write_text(w)
    (t / "models_v2/s18").mkdir(parents=True)
    for m in ("w1_eval", "wa_core", "wo_core", "wp_core", "wq_core", "wr_core", "ws_core", "wt_core", "wu_core", "wv_core", "wx_core", "wy_core", "wz_core", "wag_free", "wme_free", "wrk_free", "wcl_free", "wgt_free"):
        (t / "models_v2/s18" / (m + ".py")).write_text("x = 1\n")
    for a, v in (("ROOT", t), ("H", t / "data/regen"), ("DIRS", []), ("FILES", [])):
        monkeypatch.setattr(G, a, v)
    return t


def _check_w13(s):
    res = lambda w: "data/regen/harj_struct/%s/x/r.parquet" % w
    doc = lambda w: "docs/otchety/harj_struct/%s/SUMMARY.csv" % w
    assert all(res("W%d" % i) in s and doc("W%d" % i) in s for i in range(1, 13)) and res("W13") not in s and doc("W13") not in s
    assert all("models_v2/s18/w%s_core.py" % m in s for m in "opqrstuvxyz") and all("models_v2/s18/w%s_free.py" % m in s for m in ("ag", "me", "rk", "cl")) and "models_v2/s18/wgt_free.py" not in s


def test_snapshot_w13_guards_w1_to_w12_incl_w12_modules_but_not_own_wave(guarded):
    G.WAVE[0] = "W13"
    _check_w13(set(G.snapshot()))


def test_snapshot_w15_guards_w13_and_w14_modules_by_id_prefix(guarded):
    ws, mods = G._earlier("W15")      # W15 не подключена: охрана «следующей волны» считается по таблице и включит wgt_, wit_ после её появления
    assert "W13" in " ".join(str(d) for d in ws) and "W14" in " ".join(str(d) for d in ws) and {"wag_", "wme_", "wrk_", "wcl_", "wgt_", "wit_"} <= set(mods) and "wz_" in mods and "wg_" in mods


def test_mutation_earlier_le_instead_of_lt_is_caught(guarded, monkeypatch):
    def earlier_le(wave):
        k = int(wave[1:])
        ws = ["W1"] + [w for w in G.WAVE_TEAMS if int(w[1:]) <= k]       # мутант: `<` → `<=`
        mods = tuple(p for w in ws for p in (G.W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in G.WAVE_TEAMS[w])))
        return [d for w in ws for d in (G.H / "harj_struct" / w, G.ROOT / "docs/otchety/harj_struct" / w)], mods
    monkeypatch.setattr(G, "_earlier", earlier_le)
    G.WAVE[0] = "W13"
    with pytest.raises(AssertionError):
        _check_w13(set(G.snapshot()))


@pytest.mark.parametrize("what", [str(i) for i in range(1, 13)])
def test_compare_w13_catches_changes_in_w1_to_w12_but_not_own_dir(guarded, what):
    G.WAVE[0] = "W13"
    s = G.snapshot()
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what)).write_bytes(b"zz")
    assert G.compare(s, G.snapshot()) != []
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what)).write_bytes(("W" + what).encode())
    (guarded / "data/regen/harj_struct/W13/x/r.parquet").write_bytes(b"own")
    assert G.compare(s, G.snapshot()) == []


@pytest.mark.parametrize("mod,caught", [("wq_core", True), ("wz_core", True), ("wag_free", True), ("wme_free", True), ("wrk_free", True), ("wcl_free", True), ("wgt_free", False)])
def test_compare_w13_catches_change_in_earlier_modules_not_own_team(guarded, mod, caught):
    G.WAVE[0] = "W13"
    s = G.snapshot()
    (guarded / "models_v2/s18" / (mod + ".py")).write_text("x = 2\n")
    assert bool(G.compare(s, G.snapshot())) is caught


def test_guard_team_scan_main_and_paths(tmp_path, capsys):
    assert G.main(["--wave", "W13", "--team", "GT"]) in (0, 1) and capsys.readouterr().out.startswith("team GT:")
    for wave in ("W1", "W2", "W12"):
        assert G.main(["--wave", wave, "--team", "GT"]) == 1 and "∉" in capsys.readouterr().out
    for x in ("A", "G", "T", "AG", "CL", "GTX", "R"):
        assert G.main(["--wave", "W13", "--team", x]) == 1 and "∉" in capsys.readouterr().out
    assert G.main(["--wave", "W15"]) == 2
    d = tmp_path / "models_v2/s18"
    d.mkdir(parents=True)
    f = d / "wgt_m.py"
    f.write_text('def f(df):\n    df.to_parquet("data/regen/harj_struct/W13/GT/x.parquet")\n', encoding="utf-8")
    assert G.team_scan("GT", root=tmp_path) == []
    for w in ("W13/G", "W12/AG", "W2/G", "W11/Z", "W6/Q"):
        f.write_text('def f(df):\n    df.to_parquet("data/regen/harj_struct/%s/x.parquet")\n' % w, encoding="utf-8")
        assert G.team_scan("GT", root=tmp_path) != [], w
    f.write_text("from models_v2.s18 import wgt_core\n", encoding="utf-8")
    assert G.team_scan("GT", root=tmp_path) == []      # своя команда
    assert G.team_scan("G", root=tmp_path) == ["нет модулей wg_*.py (скан пуст)"], "скан команды G (W2) не должен подхватывать wgt_*"


# ---- очередь ----

@pytest.fixture
def q(tmp_path, monkeypatch):
    base = tmp_path / "W1"
    for a, v in (("BASE", base), ("LOG", base / "queue.log"), ("SLOTS", base / ".slots"), ("ROOT", tmp_path)):
        monkeypatch.setattr(Q, a, v)
    monkeypatch.setattr(Q, "refuse_reason", lambda path=None: "")
    return dict(cmd=[sys.executable, "-c", "pass"])


def test_queue_gt_only_with_wave_w13(q):
    assert all(Q.run("GT", 1, 4, 0.0, q["cmd"], w) == 3 for w in ("W1", "W2", "W8", "W12", "W14", "W15"))
    assert Q.run("GT", 1, 4, 0.0, q["cmd"], "W13") == 0 and "\tGT\t" in Q.LOG.read_text(encoding="utf-8")
    assert Q.main(["run", "--team", "GT", "--threads", "1", "--wave", "W13", "--"] + q["cmd"]) == 0
    assert Q.main(["run", "--team", "GT", "--threads", "1", "--"] + q["cmd"]) == 3


def test_queue_substrings_and_other_teams_refused_in_w13(q):
    """Точное сравнение: «G» (W2), «T» (W8), «AG», «CL» (W12) — не команды W13; «A» (команда W1) очередь принимает при любой волне — прежнее поведение."""
    assert all(Q.run(x, 1, 4, 0.0, q["cmd"], "W13") == 3 for x in ("G", "T", "AG", "ME", "RK", "CL", "TG", "GTX", "gt", "Z", "X"))
    assert Q.run("A", 1, 4, 0.0, q["cmd"], "W13") == 0
    assert all(Q.run(x, 1, 4, 0.0, q["cmd"], "W12") == 3 for x in IDS)


# ---- заморозка допусков ----

def test_a_frozen_allows_w13_line_and_infra_patches_in_current_file():
    import test_s18_wq_ver as V
    raw = (V.ROOT / V.W2).read_text(encoding="utf-8")
    assert '"W13": ("GT",)' in raw      # строка волны на месте (иначе тест слеп)
    V.a_frozen(texts={V.W2: raw.encode("utf-8")})
    h = lambda b: hashlib.sha256(b).hexdigest()
    tab = lambda lo: next(ln for ln in V.strip_later_waves(raw.encode("utf-8"), 2, lo).decode("utf-8").splitlines() if ln.startswith("WAVE_TEAMS = "))      # строка таблицы (строка `SKIPPED` W14 содержит "W13" — не таблица)
    assert h(V.strip_later_waves(raw.encode("utf-8"), 2, 13)) != h(raw.encode("utf-8")) and '"W13"' not in tab(13)      # 1-кортеж с запятой срезается
    assert '"W12"' in tab(13) and '"W12"' not in tab(12)


def test_zz_real_files_untouched_by_this_module():
    assert _real_state() == REAL0
