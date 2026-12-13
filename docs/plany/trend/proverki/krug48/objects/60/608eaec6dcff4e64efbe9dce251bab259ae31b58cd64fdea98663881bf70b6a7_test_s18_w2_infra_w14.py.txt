"""W14-INFRA-T: волна W14 (команда IT — идентификатор из двух букв; значение в таблице — кортеж из одного элемента `("IT",)`) в обобщённых `w1_reg` / `w1_guard` / `w1_queue` / `w1_eval_cfg`.
Главная особенность: GT (W13) не зарегистрирован (допуск не пройден), ключей `S.W13.*` нет. База W14 = N плана W13 (1060 / 3861); ключи базы — `S.W12.*` (1059 / 3850) через таблицу `SKIPPED`.
Условный план `W14-N:` в tmp_path (резерв 1, rmax 1; условный res = 3 — чтобы rmax отличался от резерва); боевой план — только тесты `real_plan`.
Главные классы ошибок: идентификатор IT — подстрока / префикс команды I (W2) или модулей `wi_*`; сравнение обязано быть точным; база без GT (1059) или из ключей W11; повторный пропуск волны.
Волна — глобальное состояние: фикстура возвращает W1 (№ 43/52). Подмены — monkeypatch; модули — боевые или копии из `W1_MUT_DIR`. Реальная регистрация W14 не запускается; последний тест сверяет sha CHECKPOINT / ALL_TRIALS и документов W1…W13."""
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

LINE14 = "W14-N: base_n=1060 base_nw=3861 res=1 res_w=2 rmax=1"
LINE14_C = "W14-N: base_n=1060 base_nw=3861 res=3 res_w=5 rmax=1"      # условный: rmax ≠ резерв
N14, NW14 = 1060 + 1, 3861 + 2
IDS = ("IT",)
GT_IDS, OLD_IDS = ("GT",), ("AG", "ME", "RK", "CL")
ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    d = os.environ.get("W1_MUT_DIR")
    if d and (Path(d) / (name + ".py")).exists():
        spec = importlib.util.spec_from_file_location(name + "_w14t", Path(d) / (name + ".py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    return importlib.import_module("models_v2.s18." + name)


G, Q = _load("w1_guard"), _load("w1_queue")


def _real_state():
    fs = [Path(RG.CKPT), Path(RG.TRIALS)] + [p for w in range(1, 14) for p in sorted((ROOT / ("docs/otchety/harj_struct/W%d" % w)).rglob("*")) if p.is_file()]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in fs if p.exists()}


REAL0 = _real_state()


@pytest.fixture(autouse=True)
def _wave_isolation():
    assert RG.WAVE[0] == "W1" and G.WAVE[0] == "W1", "волна протекла из предыдущего теста (№ 43/52)"
    yield
    RG.use_wave("W1")
    G.WAVE[0] = "W1"


def plan(tmp, text=None):
    p = tmp / "W14_STAT_PLAN.md"
    p.write_text(LINE14 + "\n" if text is None else text, encoding="utf-8")
    return p


def world(tmp, extra=None, w12=True, w13=False):
    """Боевое состояние: S.W12.* 1059 / 3850, ключей S.W13.* нет (GT не зарегистрирован). `w13=True` — GT зарегистрирован (обычный путь)."""
    w = w1world(tmp)
    base = {"S.W1.A.registered": dict(n=933, n_wide=3571, rows=1), "S.W11.Z.registered": dict(n=1045, n_wide=3795, rows=2), "plain": {"x": 1}}
    if w12:
        base.update({"S.W12.AG.registered": dict(n=1059, n_wide=3850, rows=4), "S.W12.ME.registered": dict(n=1059, n_wide=3850, rows=3), "S.W12.CL.registered": dict(n=1059, n_wide=3850, rows=2),
                     "S.W12.AG.eval": {"boot": 10000, "boot_seed": 0, "n_rows": 7}})
    if w13:
        base["S.W13.GT.registered"] = dict(n=1060, n_wide=3861, rows=1)
    w["ckpt"].write_text(dump({**base, **(extra or {})}), encoding="utf-8")
    return w


def team14(w, x="IT", ids=None):
    kw = _team(w, x, ids or ["W14-" + x + "1"])
    rewrite_reg(kw, lambda m: [r.update(role="main" if i == 0 else "ctrl") for i, r in enumerate(m["rows"])])
    return kw


# ---- таблица, идентификатор, точное сравнение ----

def test_wave_cfg_and_table():
    W = RG.W2
    assert W.WAVE_TEAMS["W14"] == IDS and W.WAVE_TEAMS["W13"] == GT_IDS and W.WAVE_TEAMS["W2"] == "GHIJ" and W.wave_cfg("W14")[0] == IDS
    assert W.wave_cfg("W14")[3] == ROOT / "docs/otchety/harj_struct/W14/W14_STAT_PLAN.md" and W.wave_cfg("W14")[2].name == "W14" and W.wave_cfg("W14")[1] == ROOT / "docs/otchety/harj_struct"      # план и выходы — в W14, документы команды — в IT/
    assert [W.wave_cfg(w)[1].name for w in ("W2", "W12", "W13")] == ["W2", "W12", "W13"] and W.DOCS_IN_ROOT == ("W14",)      # прежние волны — без изменений
    assert W.PREV["W14"] == "S.W13." and W.PREV["W13"] == "S.W12." and W.SKIPPED == {"W14": "W13"}
    assert W.LATER_TEAMS == tuple("KLMNOPQRSTUVXYZ") + OLD_IDS + GT_IDS + IDS      # идентификатор IT — целиком, не разбит на буквы «I», «T»


def all_ids():
    W = RG.W2
    return list("ABCDEF") + [i for t in W.WAVE_TEAMS.values() for i in tuple(t)]


def test_it_not_a_substring_or_prefix_of_other_teams_and_modules():
    """Конфликт с командой I (W2): «I» — подстрока «IT», префикс `wi_` ≠ префиксу `wit_`; «T» (W8) — подстрока «IT»; скан команды I не подхватывает `wit_*`."""
    ids = all_ids()
    assert len(ids) == len(set(ids)), "идентификатор команды повторяется в разных волнах"
    old = [t for w, t in RG.W2.WAVE_TEAMS.items() if isinstance(t, str)] + ["ABCDEF"]
    assert all(len(i) == 2 and i.isalpha() and i.isupper() for i in IDS)
    assert not [(i, s) for i in IDS for s in old if i in s], "идентификатор W14 — подстрока значения прежней волны"
    assert not [(a, b) for a in IDS for b in ids if a != b and (("w%s_" % a.lower()).startswith("w%s_" % b.lower()) or ("w%s_" % b.lower()).startswith("w%s_" % a.lower()))]
    assert fnmatch.fnmatch("wit_core.py", "wit_*.py") and not fnmatch.fnmatch("wit_core.py", "wi_*.py") and not fnmatch.fnmatch("wi_core.py", "wit_*.py")


def test_module_prefixes_resolve_to_at_most_one_team():
    ids = set(all_ids())
    names = [p.name for p in (ROOT / "models_v2/s18").glob("w*_*.py")]
    assert not [n for n in names if len({i for i in ids if n.startswith("w%s_" % i.lower())}) > 1]
    assert not [n for n in names if any(n.startswith("w%s_" % i.lower()) for i in IDS) and any(n.startswith("w%s_" % i.lower()) for i in ids if i not in IDS)]


INFRA_GROUPS = {"w1", "w6dx", "w8x", "w9dx", "w10x", "w11x", "w12dx"}      # префиксы модулей инфраструктуры и диагностик (не команды)


def test_id_prefix_does_not_collide_with_infra_groups():
    cur = tuple(RG.W2.WAVE_TEAMS["W14"])      # из таблицы волн (не из константы теста): подмена идентификатора в таблице должна ловиться
    assert not [i for i in cur if "w" + i.lower() in INFRA_GROUPS or any(g.startswith("w%s_" % i.lower()) for g in INFRA_GROUPS)]
    names = [p.name for p in (ROOT / "models_v2/s18").glob("w*_*.py")]
    assert not [i for i in cur if i not in IDS and any(n.startswith("w%s_" % i.lower()) for n in names)], "префикс идентификатора W14 совпал с модулями существующей команды"


def test_list_wave_exact_for_old_teams_and_new_id():
    f = RG.W2._list_wave
    assert f("IT") is True and f("I") is False and f("T") is True and f("GT") is True      # «I» (W2: base — строка) и «T» (W8) — свои волны, не путаются с «IT»
    assert f("ITT") is False and f("TI") is False and f("it") is False and f("") is False and f("IG") is False
    assert f("GM") is False and f("ER") is False and f("MERK") is False and f("GTIT") is False      # подстроки значений списков-волн — не команды


def test_guard_own_is_exact():
    own = G._own
    assert own("IT", "data/regen/harj_struct/W14/IT/x.parquet") and own("IT", "scratchpad/w14/it/x")
    assert not own("IT", "data/regen/harj_struct/W14/I/x.parquet") and not own("IT", "data/regen/harj_struct/W13/GT/x.parquet") and not own("IT", "data/regen/harj_struct/W2/I/x")
    assert own("I", "data/regen/harj_struct/W2/I/x") and not own("I", "data/regen/harj_struct/W14/IT/x.parquet") and own("T", "data/regen/harj_struct/W8/T/x") and not own("T", "data/regen/harj_struct/W14/IT/x.parquet")


# ---- регистрация: база без GT ----

def test_known_answer_n_from_w14_line_without_w13_keys_and_plan_sha(tmp_path):
    p = plan(tmp_path)
    RG.use_wave("W14", p)
    assert RG.WAVE[0] == "W14" and RG.TEAMS == IDS and RG.key_of("IT") == "S.W14.IT.registered"
    kw = team14(world(tmp_path))
    assert not [k for k in json.loads(kw["ckpt"].read_text(encoding="utf-8")) if k.startswith("S.W13")]      # GT не зарегистрирован
    assert reg(kw) == 1
    k = json.loads(kw["ckpt"].read_text(encoding="utf-8"))["S.W14.IT.registered"]
    assert (k["n"], k["n_wide"], k["n_base"], k["n_wide_base"], k["rows"]) == (N14, NW14, 1060, 3861, 1) and (N14, NW14) == (1061, 3863) and k["plan_sha256"] == sha(p) and chk(kw) == []


def test_registrar_finds_it_documents_in_it_dir_and_outputs_in_w14():
    """Урок W13 (регистратор искал `W13/GT/`, документы лежали в `GT/`): для IT документы — `docs/otchety/harj_struct/IT/`, выходы — `data/regen/harj_struct/W14/IT/`; без переноса документов."""
    RG.use_wave("W14")
    docs, out = RG._paths("IT", None, None)
    assert docs == ROOT / "docs/otchety/harj_struct/IT" and out == ROOT / "data/regen/harj_struct/W14/IT" and RG.PLAN == ROOT / "docs/otchety/harj_struct/W14/W14_STAT_PLAN.md"
    assert (docs / "CARD.md").exists() and (docs / "REG.json").exists()      # документы IT на месте (REG.json — черновик ролей листа 2)
    RG.use_wave("W13")
    assert RG._paths("GT", None, None)[0] == ROOT / "docs/otchety/harj_struct/W13/GT"      # W13: прежнее расхождение путей не трогаем (GT закрыт)


def test_known_answer_with_registered_gt_uses_ordinary_path(tmp_path):
    """Если GT когда-либо зарегистрирован (1060 / 3861), база берётся по ключам S.W13.* обычным путём — тот же N 1061 / 3863."""
    RG.use_wave("W14", plan(tmp_path))
    kw = team14(world(tmp_path, w13=True))
    assert reg(kw) == 1
    k = json.loads(kw["ckpt"].read_text(encoding="utf-8"))["S.W14.IT.registered"]
    assert (k["n"], k["n_wide"], k["n_base"], k["n_wide_base"]) == (1061, 3863, 1060, 3861)


def test_registered_gt_with_base_of_w12_refused(tmp_path):
    """Ключ S.W13.GT.registered существует, но с N 1059 / 3850 (не 1060 / 3861): обычный путь отказывает, откат на S.W12.* не допускается (мутант «всегда S.W12»)."""
    RG.use_wave("W14", plan(tmp_path))
    kw = team14(world(tmp_path, extra={"S.W13.GT.registered": dict(n=1059, n_wide=3850, rows=1)}))
    before = snap(kw)
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


def test_check_is_by_id_not_by_position(tmp_path):
    """№ 164: после регистрации IT реестр дописывает другая команда (строка в конце ALL_TRIALS) — `check` ищет строки по id и остаётся пустым."""
    from w1_reg_common import append_row
    RG.use_wave("W14", plan(tmp_path))
    kw = team14(world(tmp_path))
    assert reg(kw) == 1 and chk(kw) == []
    append_row(kw, "W14-OTHER,имя,ф,п,зарегистрирована,19.11.2026 00:00:00\n")
    assert chk(kw) == []


@pytest.mark.parametrize("rows,used,ok", [(1, 0, True), (2, 0, False), (1, 1, False)])
def test_rmax_1_and_reserve_1_sum_over_all_s_w14(tmp_path, rows, used, ok):
    RG.use_wave("W14", plan(tmp_path))
    extra = {"S.W14.ZZ.registered": dict(n=N14, n_wide=NW14, rows=used)} if used else None
    kw = team14(world(tmp_path, extra=extra), "IT", ["W14-IT%d" % i for i in range(rows)])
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
    RG.use_wave("W14", plan(tmp_path, LINE14_C + "\n"))
    kw = team14(world(tmp_path), "IT", ["W14-IT%d" % i for i in range(rows)])
    before = snap(kw)
    if ok:
        reg(kw)
        return
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


@pytest.mark.parametrize("name", ["no_w12_key", "w11_keys_only", "w12_key_n_1045", "w12_key_wide_wrong", "w12_key_counts_gt", "other_key_above_base", "w12_and_w11_mixed"])
def test_base_of_w14_is_s_w12_keys_when_gt_unregistered(tmp_path, name):
    RG.use_wave("W14", plan(tmp_path))
    w = world(tmp_path, w12=name not in ("no_w12_key", "w11_keys_only"))
    cp = json.loads(w["ckpt"].read_text(encoding="utf-8"))
    if name == "w11_keys_only":      # при откате «не на S.W12.*» (мутант) регистрация прошла бы: ключи S.W11.* уже равны базе плана W13
        cp["S.W11.Z.registered"] = dict(n=1059, n_wide=3850, rows=2)
    if name == "w12_and_w11_mixed":      # есть S.W12.* (1059 / 3850) и ключ S.W11 с другим N — база обязана отказать из-за «чужого ключа выше базы» только при n > 1060; здесь 1059 < 1060 → принимается (контроль слепоты)
        cp["S.W11.Z.registered"] = dict(n=1059, n_wide=3850, rows=2)
        w["ckpt"].write_text(dump(cp), encoding="utf-8")
        assert reg(team14(w)) == 1
        return
    cp.update({"w12_key_n_1045": {"S.W12.AG.registered": dict(n=1045, n_wide=3850, rows=4)}, "w12_key_wide_wrong": {"S.W12.AG.registered": dict(n=1059, n_wide=3791, rows=4)},
               "w12_key_counts_gt": {"S.W12.AG.registered": dict(n=1060, n_wide=3861, rows=4), "S.W12.ME.registered": dict(n=1060, n_wide=3861, rows=3), "S.W12.CL.registered": dict(n=1060, n_wide=3861, rows=2)},      # все S.W12.* с N 1060 / 3861: ключи базы обязаны быть 1059 / 3850 (база плана W13) — отказ (мутант «exp не заменён» их принял бы)
               "other_key_above_base": {"S.AA.registered": dict(n=1100, n_wide=3000)}}.get(name, {}))
    w["ckpt"].write_text(dump(cp), encoding="utf-8")
    kw = team14(w)
    before = snap(kw)
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


@pytest.mark.parametrize("bn,bw", [(1059, 3850), (1061, 3863), (1060, 3850), (1059, 3861)])
def test_plan_base_must_equal_n_of_w13_plan_when_gt_unregistered(tmp_path, bn, bw):
    """База плана W14 обязана быть N плана W13 (1060 / 3861): GT не вычеркнут из N и не удвоен; расхождение — отказ до записи."""
    RG.use_wave("W14", plan(tmp_path, "W14-N: base_n=%d base_nw=%d res=1 res_w=2 rmax=1\n" % (bn, bw)))
    kw = team14(world(tmp_path))
    before = snap(kw)
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before


def test_w12_eval_key_is_not_part_of_base_and_rk_absence_is_fine(tmp_path):
    RG.use_wave("W14", plan(tmp_path))
    w = world(tmp_path)
    cp = json.loads(w["ckpt"].read_text(encoding="utf-8"))
    assert "S.W12.RK.registered" not in cp and "S.W12.AG.eval" in cp
    assert reg(team14(w)) == 1


@pytest.mark.parametrize("text", [None, "# нет\n", "W13-N: base_n=1060 base_nw=3861 res=1 res_w=2 rmax=1\n", "W14-N: base_n=1060 base_nw=3861 res=1 res_w=2\n", "W14-N: base_n=1060 base_nw=3861 res=1 res_w=2 rmax=2\n"])
def test_w14_plan_without_valid_line_refuses_and_wave_stays(tmp_path, text):
    p = tmp_path / "W14_STAT_PLAN.md"
    if text is not None:
        p.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit):
        RG.use_wave("W14", p)
    assert RG.WAVE[0] == "W1" and RG.TEAMS == tuple("ABCDEF")


def test_unknown_wave_w15_refused(tmp_path):
    with pytest.raises(SystemExit):
        RG.use_wave("W15", plan(tmp_path, LINE14 + "\nW15-N: base_n=1061 base_nw=3863 res=2 res_w=4 rmax=2\n"))
    assert RG.WAVE[0] == "W1"


@pytest.mark.parametrize("other", ["A", "G", "I", "T", "E", "Z", "AG", "ME", "RK", "CL", "GT", "ITX", "it", "TI", "W"])
def test_foreign_and_substring_ids_refused_in_w14(tmp_path, other):
    """Одиночные буквы прежних волн (в том числе «I», «T» — части «IT»), команды W12 и W13, подстроки и нижний регистр — не команды W14 (отказ до записи)."""
    w = world(tmp_path)
    o = _team(w, other, [other + "0"])
    RG.use_wave("W14", plan(tmp_path))
    before = snap(o)
    with pytest.raises(SystemExit):
        reg(o)
    assert snap(o) == before


def test_it_refused_in_other_waves(tmp_path):
    w = world(tmp_path)
    with pytest.raises(SystemExit):
        reg(team14(w))      # W1
    for wave, line in (("W13", "W13-N: base_n=1059 base_nw=3850 res=1 res_w=11 rmax=1\n"), ("W12", "W12-N: base_n=1045 base_nw=3795 res=14 res_w=55 rmax=4\n"), ("W2", "W2-N: base_n=933 base_nw=3571 res=48 res_w=96 rmax=12\n")):
        p = tmp_path / ("%s_STAT_PLAN.md" % wave)
        p.write_text(line, encoding="utf-8")
        RG.use_wave(wave, p)
        with pytest.raises(SystemExit):
            reg(team14(w))
        RG.use_wave("W1")


def test_w13_row_still_registrable_after_w14_connected(tmp_path):
    """Подключение W14 не меняет базу и N W13: GT регистрируется по-прежнему (1060 / 3861) от ключей S.W12.*, строка SKIPPED волны W13 не касается."""
    p = tmp_path / "W13_STAT_PLAN.md"
    p.write_text("W13-N: base_n=1059 base_nw=3850 res=1 res_w=11 rmax=1\n", encoding="utf-8")
    RG.use_wave("W13", p)
    kw = _team(world(tmp_path), "GT", ["W13-GT1"])
    assert reg(kw) == 1
    k = json.loads(kw["ckpt"].read_text(encoding="utf-8"))["S.W13.GT.registered"]
    assert (k["n"], k["n_wide"]) == (1060, 3861)


def test_w14_manifest_is_a_list_wave_without_factorial_plan(tmp_path):
    """IT — волна ≥ W4: списковые поля vs допустимы, факторный план (cell) и refit — нет; одна строка (main) допустима."""
    RG.use_wave("W14", plan(tmp_path, "W14-N: base_n=1060 base_nw=3861 res=3 res_w=5 rmax=2\n"))      # rmax 2: отказ — из-за cell, а не из-за числа строк
    w = world(tmp_path)
    ok = _team(w, "IT", ["W14-IT1", "W14-IT2"])
    rewrite_reg(ok, lambda m: [r.update(role=ro, **ex) for r, (ro, ex) in zip(m["rows"], (("main", {}), ("var", {"base": ["S-RCK", "W1-A"]})))])
    assert reg(ok) == 2
    w = world(tmp_path)
    bad = _team(w, "IT", ["W14-IT1", "W14-IT2"])
    rewrite_reg(bad, lambda m: [r.update(role=ro, **ex) for r, (ro, ex) in zip(m["rows"], (("main", {"cell": "11"}), ("fac", {"cell": "10"})))])
    with pytest.raises(SystemExit):
        reg(bad)
    refit = _team(w, "IT", ["W14-IT1"])
    rewrite_reg(refit, lambda m: [r.update(role="main", refit="S-RCK") for r in m["rows"]])
    with pytest.raises(SystemExit):
        reg(refit)


# ---- план и оценщик ----

def _eval_cfg():
    import models_v2.s18.w1_eval_cfg as C
    import models_v2.s18.w1_eval_ids as I
    return C, I


def test_real_plan_machine_lines_are_parsed_by_registrar_and_evaluator():
    """Боевой `W14_STAT_PLAN.md`: регистратор — N 1061 / 3863, база 1060 / 3861, rmax 1, res 1; оценщик — база = N плана W13 (цепочка `wave_of`), команда IT, один сохранённый канал, m волны 1."""
    assert RG.W2.plan_n(wave="W14") == (1061, 1060, 3863, 3861, 1, 1) and RG.W2.plan_n(wave="W13") == (1060, 1059, 3861, 3850, 1, 1)
    C, I = _eval_cfg()
    w, prev = C.wave_of("W14"), C.wave_of("W13")
    assert (prev.n, prev.nw) == (1060, 3861) and (w.n_base, w.nw_base) == (1060, 3861)
    assert (w.n, w.nw, w.rmax, w.res, w.res_w, w.m_wave, w.srck_ref) == (1061, 3863, 1, 1, 2, 1, False) and w.teams == IDS
    assert [s[0] for s in w.saved] == ["W9-U1n"] and [s[2] for s in w.saved] == [0.211398]
    assert C.team("IT", w) == "IT" and C.reg_key("IT", w) == "S.W14.IT.registered" and C.eval_key("IT", w) == "S.W14.IT.eval"
    for bad in ("I", "T", "GT", "AG", "ITX"):
        with pytest.raises(SystemExit):
            C.team(bad, w)
    assert w.v == "w14-eval-1"


def test_real_plan_saved_qlike_equals_prior_table():
    """QLIKE сохранённого канала (6 знаков) — из прежней таблицы W12 (`EVAL_TABLE.csv`), не из памяти."""
    C, I = _eval_cfg()
    w = C.wave_of("W14")
    lines = [ln for ln in (ROOT / "docs/otchety/harj_struct/W12/AG/EVAL_TABLE.csv").read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]
    head = lines[0].split(",")
    want = [round(float(ln.split(",")[head.index("qlike")]), 6) for ln in lines[1:] if ln.split(",")[0] == "W9-U1n"]
    assert {s[0]: [s[2]] for s in w.saved} == {"W9-U1n": want}


def test_real_plan_registrar_base_equals_evaluator_chain_and_gt_is_counted():
    """Регистратор и оценщик согласованы: база W14 = N плана W13 (GT учтён, 1060 / 3861); без GT (1059 / 3850) оценщик отказал бы."""
    C, I = _eval_cfg()
    text = (ROOT / "docs/otchety/harj_struct/W14/W14_STAT_PLAN.md").read_text(encoding="utf-8")
    prev = C.wave_of("W13")
    assert C.plan_wave("W14", text, prev).n_base == prev.n == RG.W2.plan_n(wave="W13")[0]
    with pytest.raises(SystemExit):
        C.plan_wave("W14", text.replace("base_n=1060 base_nw=3861", "base_n=1059 base_nw=3850"), prev)


def test_eval_roles_refuse_single_row_team_so_it_is_evaluated_outside_w1_eval(tmp_path):
    """Решение плана W14 разд. 10 (класс № 193): оценщик требует main + abl; у IT одна основная строка — `roles` откажет, строка H-IT1 считается модулем статистика через `a_eval_tab._row`."""
    C, I = _eval_cfg()
    reg_path = tmp_path / "REG.json"
    reg_path.write_text(json.dumps(dict(team="IT", rows=[dict(id="W14-IT1", name="n", formula="f", params="p", status="s", role="main")])), encoding="utf-8")
    k = dict(n=1061, n_base=1060, n_wide=3863, n_wide_base=3861, rows=1, ids=["W14-IT1"], roles={}, reg_sha256=sha(reg_path))
    with pytest.raises(SystemExit) as e:
        C.roles({"S.W14.IT.registered": k}, "IT", reg_path, "W14")
    assert "abl 0" in str(e.value)


def _bad_ids_refused(C, text, prev):
    for bad in ("ITX", "it", "I1", "IT IT", "", "I-T"):
        with pytest.raises(SystemExit):
            C.plan_wave("W14", re.sub(r"^W14-TEAMS:.*$", "W14-TEAMS: " + bad, text, flags=re.M), prev)
    with pytest.raises(SystemExit):
        C.plan_wave("W14", text + "\nW14-TEAMS: IT\n", prev)      # две строки TEAMS
    with pytest.raises(SystemExit):
        C.plan_wave("W14", re.sub(r"^(W14-SAVED:.*)$", r"\1 IT=data/x.parquet:0.2", text, flags=re.M), prev)      # сохранённый ряд с именем команды


def test_eval_plan_wave_accepts_it_and_rejects_bad_ids():
    C, I = _eval_cfg()
    text = (ROOT / "docs/otchety/harj_struct/W14/W14_STAT_PLAN.md").read_text(encoding="utf-8")
    prev = C.wave_of("W13")
    with pytest.raises(SystemExit):
        I.ORIG("W14", text, prev)      # прежний разбор двухбуквенные не принимает (поэтому и нужен w1_eval_ids)
    w = C.plan_wave("W14", text, prev)
    assert w.teams == IDS and (w.n_base, w.nw_base, w.n, w.nw, w.rmax) == (1060, 3861, 1061, 3863, 1)
    _bad_ids_refused(C, text, prev)


def test_mutation_eval_ids_three_letters_allowed_is_caught(monkeypatch):
    C, I = _eval_cfg()
    text = (ROOT / "docs/otchety/harj_struct/W14/W14_STAT_PLAN.md").read_text(encoding="utf-8")
    monkeypatch.setattr(I, "ID", re.compile(r"[A-Z]+"))
    with pytest.raises(BaseException):
        _bad_ids_refused(C, text, C.wave_of("W13"))


EVAL_CFG_SHA = "c6642019bc535ed629c989efae266a54f79c7c8293fdba763f6f32d2b5885350"      # sha256 `w1_eval_cfg.py` на 17.11.2026 (до W12-INFRA); W14 его не меняет


def test_w1_eval_cfg_bytes_are_frozen():
    assert hashlib.sha256((ROOT / "models_v2/s18/w1_eval_cfg.py").read_bytes()).hexdigest() == EVAL_CFG_SHA


# ---- охрана (guard) ----

@pytest.fixture
def guarded(tmp_path, monkeypatch):
    t = tmp_path
    for w in ["W%d" % i for i in range(1, 15)]:
        (t / "data/regen/harj_struct" / w / "x").mkdir(parents=True)
        (t / "data/regen/harj_struct" / w / "x" / "r.parquet").write_bytes(w.encode())
        (t / "docs/otchety/harj_struct" / w).mkdir(parents=True)
        (t / "docs/otchety/harj_struct" / w / "SUMMARY.csv").write_text(w)
    (t / "models_v2/s18").mkdir(parents=True)
    for m in ("w1_eval", "wa_core", "wo_core", "wp_core", "wq_core", "wr_core", "ws_core", "wt_core", "wu_core", "wv_core", "wx_core", "wy_core", "wz_core", "wag_free", "wme_free", "wrk_free", "wcl_free", "wgt_free", "wit_free"):
        (t / "models_v2/s18" / (m + ".py")).write_text("x = 1\n")
    for a, v in (("ROOT", t), ("H", t / "data/regen"), ("DIRS", []), ("FILES", [])):
        monkeypatch.setattr(G, a, v)
    return t


def _check_w14(s):
    res = lambda w: "data/regen/harj_struct/%s/x/r.parquet" % w
    doc = lambda w: "docs/otchety/harj_struct/%s/SUMMARY.csv" % w
    assert all(res("W%d" % i) in s and doc("W%d" % i) in s for i in range(1, 14)) and res("W14") not in s and doc("W14") not in s
    assert all("models_v2/s18/w%s_core.py" % m in s for m in "opqrstuvxyz") and all("models_v2/s18/w%s_free.py" % m in s for m in ("ag", "me", "rk", "cl", "gt")) and "models_v2/s18/wit_free.py" not in s


def test_snapshot_w14_guards_w1_to_w13_incl_gt_modules_but_not_own_wave(guarded):
    G.WAVE[0] = "W14"
    _check_w14(set(G.snapshot()))


def test_mutation_earlier_le_instead_of_lt_is_caught(guarded, monkeypatch):
    def earlier_le(wave):
        k = int(wave[1:])
        ws = ["W1"] + [w for w in G.WAVE_TEAMS if int(w[1:]) <= k]       # мутант: `<` → `<=`
        mods = tuple(p for w in ws for p in (G.W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in G.WAVE_TEAMS[w])))
        return [d for w in ws for d in (G.H / "harj_struct" / w, G.ROOT / "docs/otchety/harj_struct" / w)], mods
    monkeypatch.setattr(G, "_earlier", earlier_le)
    G.WAVE[0] = "W14"
    with pytest.raises(AssertionError):
        _check_w14(set(G.snapshot()))


@pytest.mark.parametrize("what", [str(i) for i in range(1, 14)])
def test_compare_w14_catches_changes_in_w1_to_w13_but_not_own_dir(guarded, what):
    G.WAVE[0] = "W14"
    s = G.snapshot()
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what)).write_bytes(b"zz")
    assert G.compare(s, G.snapshot()) != []
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what)).write_bytes(("W" + what).encode())
    (guarded / "data/regen/harj_struct/W14/x/r.parquet").write_bytes(b"own")
    assert G.compare(s, G.snapshot()) == []


@pytest.mark.parametrize("mod,caught", [("wq_core", True), ("wz_core", True), ("wag_free", True), ("wrk_free", True), ("wcl_free", True), ("wgt_free", True), ("wit_free", False)])
def test_compare_w14_catches_change_in_earlier_modules_not_own_team(guarded, mod, caught):
    G.WAVE[0] = "W14"
    s = G.snapshot()
    (guarded / "models_v2/s18" / (mod + ".py")).write_text("x = 2\n")
    assert bool(G.compare(s, G.snapshot())) is caught


def test_guard_team_scan_main_and_paths(tmp_path, capsys):
    assert G.main(["--wave", "W14", "--team", "IT"]) in (0, 1) and capsys.readouterr().out.startswith("team IT:")
    for wave in ("W1", "W2", "W12", "W13"):
        assert G.main(["--wave", wave, "--team", "IT"]) == 1 and "∉" in capsys.readouterr().out
    for x in ("A", "I", "T", "GT", "AG", "CL", "ITX", "R"):
        assert G.main(["--wave", "W14", "--team", x]) == 1 and "∉" in capsys.readouterr().out
    assert G.main(["--wave", "W15"]) == 2
    d = tmp_path / "models_v2/s18"
    d.mkdir(parents=True)
    f = d / "wit_m.py"
    f.write_text('def f(df):\n    df.to_parquet("data/regen/harj_struct/W14/IT/x.parquet")\n', encoding="utf-8")
    assert G.team_scan("IT", root=tmp_path) == []
    for w in ("W14/I", "W13/GT", "W12/AG", "W2/I", "W11/Z", "W6/Q"):
        f.write_text('def f(df):\n    df.to_parquet("data/regen/harj_struct/%s/x.parquet")\n' % w, encoding="utf-8")
        assert G.team_scan("IT", root=tmp_path) != [], w
    f.write_text("from models_v2.s18 import wit_core\n", encoding="utf-8")
    assert G.team_scan("IT", root=tmp_path) == []      # своя команда
    f.write_text("from models_v2.s18 import wgt_core\n", encoding="utf-8")
    assert G.team_scan("IT", root=tmp_path) == [], "причина отдельной волны W14: `wit_*` обязан импортировать `wgt_*` (другая волна), в W13 рядом с GT скан запретил бы импорт"
    assert G.team_scan("GT", root=tmp_path) == ["нет модулей wgt_*.py (скан пуст)"] and G.team_scan("I", root=tmp_path) == ["нет модулей wi_*.py (скан пуст)"], "скан команды I (W2) не должен подхватывать wit_*"


# ---- очередь ----

@pytest.fixture
def q(tmp_path, monkeypatch):
    base = tmp_path / "W1"
    for a, v in (("BASE", base), ("LOG", base / "queue.log"), ("SLOTS", base / ".slots"), ("ROOT", tmp_path)):
        monkeypatch.setattr(Q, a, v)
    monkeypatch.setattr(Q, "refuse_reason", lambda path=None: "")
    return dict(cmd=[sys.executable, "-c", "pass"])


def test_queue_it_only_with_wave_w14(q):
    assert all(Q.run("IT", 1, 4, 0.0, q["cmd"], w) == 3 for w in ("W1", "W2", "W8", "W12", "W13", "W15"))
    assert Q.run("IT", 1, 4, 0.0, q["cmd"], "W14") == 0 and "\tIT\t" in Q.LOG.read_text(encoding="utf-8")
    assert Q.main(["run", "--team", "IT", "--threads", "1", "--wave", "W14", "--"] + q["cmd"]) == 0
    assert Q.main(["run", "--team", "IT", "--threads", "1", "--"] + q["cmd"]) == 3


def test_queue_substrings_and_other_teams_refused_in_w14(q):
    """Точное сравнение: «I» (W2), «T» (W8), «GT» (W13), «AG», «CL» (W12) — не команды W14; «A» (команда W1) очередь принимает при любой волне — прежнее поведение."""
    assert all(Q.run(x, 1, 4, 0.0, q["cmd"], "W14") == 3 for x in ("I", "T", "GT", "AG", "ME", "RK", "CL", "TI", "ITX", "it", "Z", "X"))
    assert Q.run("A", 1, 4, 0.0, q["cmd"], "W14") == 0
    assert all(Q.run(x, 1, 4, 0.0, q["cmd"], "W13") == 3 for x in IDS)


# ---- заморозка допусков и GT/FREEZE.json ----

def test_a_frozen_allows_w14_line_and_infra_patches_in_current_file():
    import test_s18_wq_ver as V
    raw = (V.ROOT / V.W2).read_text(encoding="utf-8")
    assert '"W14": ("IT",)' in raw and "SKIPPED" in raw      # строка волны и таблица на месте (иначе тест слеп)
    V.a_frozen(texts={V.W2: raw.encode("utf-8")})
    h = lambda b: hashlib.sha256(b).hexdigest()
    tab = lambda lo: next(ln for ln in V.strip_later_waves(raw.encode("utf-8"), 2, lo).decode("utf-8").splitlines() if ln.startswith("WAVE_TEAMS = "))
    assert h(V.strip_later_waves(raw.encode("utf-8"), 2, 14)) != h(raw.encode("utf-8")) and '"W14"' not in tab(14) and '"W13"' in tab(14) and '"W13"' not in tab(13)
    assert V.undo_patches(raw.encode("utf-8"), V.W2, V.PATCHES_W14).decode("utf-8").count("SKIPPED") == 0      # три пары W14 откатываются целиком


@pytest.mark.parametrize("bad", ["plan_n(wave=sk)[:4]|plan_n(wave=sk)[:3]", "PREV[sk], (nb_s, wb_s)|PREV[wave], (nb, wb)", "if (nb, wb) != (n_s, nw_s):|if False:", "(d.parent if wave in DOCS_IN_ROOT else d)|(d.parent if wave in DOCS_IN_ROOT + (\"W13\",) else d)"])
def test_a_frozen_catches_other_edit_of_w14_body(bad):
    """Допуск Q (W6): допустимы точные пары W14-INFRA; любая иная правка тела `w2_n` — красный."""
    import test_s18_wq_ver as V
    old, new = bad.split("|")
    raw = (V.ROOT / V.W2).read_text(encoding="utf-8")
    assert raw.count(old) == 1
    with pytest.raises(AssertionError):
        V.a_frozen(texts={V.W2: raw.replace(old, new).encode("utf-8")})


def test_gt_freeze_has_exactly_one_legal_divergence_w1_reg_w2():
    """GT закрыт и не правится: единственное расхождение `GT/FREEZE.json` — sha `models_v2/s18/w1_reg_w2.py` (строка волны W14 и `SKIPPED`); прочие файлы эталона (wgt_*, GT/*, замыкание) совпадают."""
    fr = json.loads((ROOT / "docs/otchety/harj_struct/GT/FREEZE.json").read_text(encoding="utf-8"))["sha256"]
    ref = {**fr["files"], **fr["closure"]}
    diff = sorted(k for k, v in ref.items() if hashlib.sha256((ROOT / k).read_bytes()).hexdigest() != v)
    assert diff == ["models_v2/s18/w1_reg_w2.py"], diff


def test_zz_real_files_untouched_by_this_module():
    assert _real_state() == REAL0
