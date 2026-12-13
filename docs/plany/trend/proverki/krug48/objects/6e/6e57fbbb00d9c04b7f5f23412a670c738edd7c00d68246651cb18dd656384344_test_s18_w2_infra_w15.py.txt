"""W15-INFRA-T: волна W15 (девять команд из двух букв DR, BD, SV, HW, HR, LB, BR, TW, WP — кортеж в таблице) в обобщённых `w1_reg` / `w1_guard` / `w1_queue`.
Главная особенность: ни GT (W13), ни IT (W14) не зарегистрированы (допуск не пройден), ключей `S.W13.*`, `S.W14.*` нет. База W15 = N плана W14 (1061 / 3863); цепочка `SKIPPED` W15 → W14 → W13 перешагивает ДВЕ волны;
ключи базы — `S.W12.*` (1059 / 3850 = база плана W13). Если GT и/или IT зарегистрированы, база берётся по их ключам обычным путём (тот же N).
Условный план `W15-N:` в tmp_path (res 3, rmax 2, база 1061 / 3863 — N плана W14); боевой `W15_STAT_PLAN.md` (пишет статистик) читает один условный тест — при его отсутствии он пропускается.
Главные классы ошибок: перешагнута одна волна вместо двух (ключи `S.W13.*` ожидаются, а их нет); база из плана W13 / ключей W11; идентификаторы-подстроки; повторный пропуск.
Волна — глобальное состояние: фикстура возвращает W1 (№ 43/52). Реальная регистрация W15 не запускается; последний тест сверяет sha CHECKPOINT / ALL_TRIALS и документов W1…W14."""
import fnmatch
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

LINE15 = "W15-N: base_n=1061 base_nw=3863 res=3 res_w=6 rmax=2"
N15, NW15 = 1061 + 3, 3863 + 6
IDS = ("DR", "BD", "SV", "HW", "HR", "LB", "BR", "TW", "WP")
GT_IDS, IT_IDS, OLD_IDS = ("GT",), ("IT",), ("AG", "ME", "RK", "CL")
ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    d = os.environ.get("W1_MUT_DIR")
    if d and (Path(d) / (name + ".py")).exists():
        spec = importlib.util.spec_from_file_location(name + "_w15t", Path(d) / (name + ".py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    return importlib.import_module("models_v2.s18." + name)


G, Q = _load("w1_guard"), _load("w1_queue")


def _real_state():
    fs = [Path(RG.CKPT), Path(RG.TRIALS)] + [p for w in range(1, 15) for p in sorted((ROOT / ("docs/otchety/harj_struct/W%d" % w)).rglob("*")) if p.is_file()]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in fs if p.exists()}


REAL0 = _real_state()


@pytest.fixture(autouse=True)
def _wave_isolation():
    assert RG.WAVE[0] == "W1" and G.WAVE[0] == "W1", "волна протекла из предыдущего теста (№ 43/52)"
    yield
    RG.use_wave("W1")
    G.WAVE[0] = "W1"


def plan(tmp, text=None):
    p = tmp / "W15_STAT_PLAN.md"
    p.write_text(LINE15 + "\n" if text is None else text, encoding="utf-8")
    return p


def world(tmp, extra=None, w12=True, w13=False, w14=False):
    """Боевое состояние: S.W12.* 1059 / 3850, ключей S.W13.*, S.W14.* нет. `w13=True` — GT зарегистрирован (1060 / 3861), `w14=True` — IT (1061 / 3863)."""
    w = w1world(tmp)
    base = {"S.W1.A.registered": dict(n=933, n_wide=3571, rows=1), "S.W11.Z.registered": dict(n=1045, n_wide=3795, rows=2), "plain": {"x": 1}}
    if w12:
        base.update({"S.W12.AG.registered": dict(n=1059, n_wide=3850, rows=4), "S.W12.ME.registered": dict(n=1059, n_wide=3850, rows=3), "S.W12.CL.registered": dict(n=1059, n_wide=3850, rows=2),
                     "S.W12.AG.eval": {"boot": 10000, "boot_seed": 0, "n_rows": 7}})
    if w13:
        base["S.W13.GT.registered"] = dict(n=1060, n_wide=3861, rows=1)
    if w14:
        base["S.W14.IT.registered"] = dict(n=1061, n_wide=3863, rows=1)
    w["ckpt"].write_text(dump({**base, **(extra or {})}), encoding="utf-8")
    return w


def team15(w, x="DR", ids=None):
    kw = _team(w, x, ids or ["W15-" + x + "1"])
    rewrite_reg(kw, lambda m: [r.update(role="main" if i == 0 else "ctrl") for i, r in enumerate(m["rows"])])
    return kw


def keys(kw):
    return json.loads(kw["ckpt"].read_text(encoding="utf-8"))


def refused(kw):
    before = snap(kw)
    with pytest.raises(SystemExit):
        reg(kw)
    assert snap(kw) == before      # отказ до записи (№ 174)


# ---- таблица, идентификаторы, точное сравнение ----

def test_wave_cfg_and_table():
    W = RG.W2
    assert W.WAVE_TEAMS["W15"] == IDS and W.WAVE_TEAMS["W14"] == IT_IDS and W.WAVE_TEAMS["W13"] == GT_IDS and W.WAVE_TEAMS["W2"] == "GHIJ" and W.wave_cfg("W15")[0] == IDS
    assert W.wave_cfg("W15")[3] == ROOT / "docs/otchety/harj_struct/W15/W15_STAT_PLAN.md" and W.wave_cfg("W15")[2].name == "W15" and W.wave_cfg("W15")[1] == ROOT / "docs/otchety/harj_struct/W15"      # документы команд — W15/<ID>/
    assert W.DOCS_IN_ROOT == ("W14",) and [W.wave_cfg(w)[1].name for w in ("W2", "W12", "W13")] == ["W2", "W12", "W13"] and W.wave_cfg("W14")[1] == ROOT / "docs/otchety/harj_struct"      # прежние волны — без изменений
    assert W.PREV["W15"] == "S.W14." and W.PREV["W14"] == "S.W13." and W.PREV["W13"] == "S.W12." and W.SKIPPED == {"W14": "W13", "W15": "W14"}
    assert W.LATER_TEAMS == tuple("KLMNOPQRSTUVXYZ") + OLD_IDS + GT_IDS + IT_IDS + IDS      # идентификаторы — целиком, не разбиты на буквы


def all_ids():
    return list("ABCDEF") + [i for t in RG.W2.WAVE_TEAMS.values() for i in tuple(t)]


def test_ids_are_unique_two_letters_and_not_substrings_of_old_values():
    ids = all_ids()
    assert len(ids) == len(set(ids)), "идентификатор команды повторяется в разных волнах"
    old = [t for w, t in RG.W2.WAVE_TEAMS.items() if isinstance(t, str)] + ["ABCDEF"]
    assert all(len(i) == 2 and i.isalpha() and i.isupper() for i in IDS)
    assert not [(i, s) for i in IDS for s in old if i in s], "идентификатор W15 — подстрока значения прежней волны"


def test_module_prefixes_resolve_to_one_team_and_do_not_collide():
    ids = set(all_ids())
    names = [p.name for p in (ROOT / "models_v2/s18").glob("w*_*.py")]
    assert not [n for n in names if len({i for i in ids if n.startswith("w%s_" % i.lower())}) > 1]
    assert not [(a, b) for a in IDS for b in ids if a != b and (("w%s_" % a.lower()).startswith("w%s_" % b.lower()) or ("w%s_" % b.lower()).startswith("w%s_" % a.lower()))]
    cur = tuple(RG.W2.WAVE_TEAMS["W15"])      # из таблицы волн (не из константы теста): подмена идентификатора ловится
    assert not [i for i in cur if i not in IDS and any(n.startswith("w%s_" % i.lower()) for n in names)], "префикс идентификатора W15 совпал с модулями существующей команды"
    for i in IDS:      # fnmatch: `w<id>_*` не подхватывает модули команд с короткими идентификаторами и обратно
        assert fnmatch.fnmatch("w%s_core.py" % i.lower(), "w%s_*.py" % i.lower()) and not fnmatch.fnmatch("w%s_core.py" % i.lower(), "w%s_*.py" % i[0].lower())


def test_list_wave_exact_for_old_teams_and_new_ids():
    f = RG.W2._list_wave
    assert all(f(i) is True for i in IDS)
    assert {x: f(x) for x in "HBDWLSVTRP"} == {"H": False, "B": False, "D": False, "W": False, "L": False, "S": True, "V": True, "T": True, "R": True, "P": True}      # одиночные буквы — свои прежние волны, не путаются с идентификаторами W15
    assert not any(f(x) for x in ("DRX", "dr", "RD", "WPX", "SVHW", "HWHR", "", "DB", "TWT", "IT_", "WW"))      # подстроки и склейки — не команды


def test_guard_own_is_exact():
    own = G._own
    assert own("DR", "data/regen/harj_struct/W15/DR/x.parquet") and own("DR", "scratchpad/w15/dr/x") and own("WP", "data/regen/harj_struct/W15/WP/x")
    assert not own("DR", "data/regen/harj_struct/W15/D/x.parquet") and not own("DR", "data/regen/harj_struct/W15/BD/x.parquet") and not own("DR", "data/regen/harj_struct/W14/IT/x") and not own("DR", "data/regen/harj_struct/W2/I/x")
    assert own("H", "data/regen/harj_struct/W2/H/x") and not own("H", "data/regen/harj_struct/W15/HW/x") and own("HW", "data/regen/harj_struct/W15/HW/x") and not own("HW", "data/regen/harj_struct/W15/HR/x")


# ---- регистрация: цепочка через две незарегистрированные волны ----

def test_known_answer_n_from_w15_line_without_w13_w14_keys_and_plan_sha(tmp_path):
    p = plan(tmp_path)
    RG.use_wave("W15", p)
    assert RG.WAVE[0] == "W15" and RG.TEAMS == IDS and RG.key_of("DR") == "S.W15.DR.registered"
    kw = team15(world(tmp_path))
    assert not [k for k in keys(kw) if k.startswith(("S.W13", "S.W14"))]      # GT и IT не зарегистрированы
    assert reg(kw) == 1
    k = keys(kw)["S.W15.DR.registered"]
    assert (k["n"], k["n_wide"], k["n_base"], k["n_wide_base"], k["rows"]) == (N15, NW15, 1061, 3863, 1) and (N15, NW15) == (1064, 3869) and k["plan_sha256"] == sha(p) and chk(kw) == []


@pytest.mark.parametrize("x", IDS)
def test_each_id_registers_with_own_key_and_the_same_n(tmp_path, x):
    RG.use_wave("W15", plan(tmp_path))
    kw = team15(world(tmp_path), x)
    assert reg(kw) == 1
    k = keys(kw)["S.W15.%s.registered" % x]
    assert (k["n"], k["n_wide"], k["n_base"], k["n_wide_base"]) == (N15, NW15, 1061, 3863) and chk(kw) == []


def test_registrar_documents_in_w15_id_dir_and_outputs_in_w15(tmp_path):
    RG.use_wave("W15", plan(tmp_path))      # боевого плана может ещё не быть: путь плана проверяет test_wave_cfg_and_table
    docs, out = RG._paths("DR", None, None)
    assert docs == ROOT / "docs/otchety/harj_struct/W15/DR" and out == ROOT / "data/regen/harj_struct/W15/DR"
    RG.use_wave("W14")
    assert RG._paths("IT", None, None)[0] == ROOT / "docs/otchety/harj_struct/IT"      # W14: документы в IT/ — без изменений


@pytest.mark.parametrize("w13,w14", [(True, False), (False, True), (True, True)])
def test_registered_gt_and_or_it_use_ordinary_path_same_n(tmp_path, w13, w14):
    """GT и/или IT зарегистрированы: база по ключам ближайшей зарегистрированной волны (IT 1061 / 3863 или GT 1060 / 3861), тот же N 1064 / 3869."""
    RG.use_wave("W15", plan(tmp_path))
    kw = team15(world(tmp_path, w13=w13, w14=w14))
    assert reg(kw) == 1
    k = keys(kw)["S.W15.DR.registered"]
    assert (k["n"], k["n_wide"], k["n_base"], k["n_wide_base"]) == (1064, 3869, 1061, 3863)


@pytest.mark.parametrize("extra", [{"S.W14.IT.registered": dict(n=1060, n_wide=3861, rows=1)}, {"S.W14.IT.registered": dict(n=1059, n_wide=3850, rows=1)}, {"S.W14.IT.registered": dict(n=1061, n_wide=3861, rows=1)}])
def test_registered_it_with_wrong_base_refused_no_fallback_to_w12(tmp_path, extra):
    RG.use_wave("W15", plan(tmp_path))
    refused(team15(world(tmp_path, extra=extra)))


@pytest.mark.parametrize("extra", [{"S.W13.GT.registered": dict(n=1059, n_wide=3850, rows=1)}, {"S.W13.GT.registered": dict(n=1061, n_wide=3863, rows=1)}])
def test_registered_gt_without_it_with_wrong_base_refused(tmp_path, extra):
    """IT не зарегистрирован, GT есть, но N не 1060 / 3861: второй шаг цепочки не откатывается на S.W12.*."""
    RG.use_wave("W15", plan(tmp_path))
    refused(team15(world(tmp_path, extra=extra)))


def test_check_is_by_id_not_by_position(tmp_path):
    """№ 164: после регистрации DR реестр дописывает другая команда — `check` ищет строки по id и остаётся пустым."""
    from w1_reg_common import append_row
    RG.use_wave("W15", plan(tmp_path))
    kw = team15(world(tmp_path))
    assert reg(kw) == 1 and chk(kw) == []
    append_row(kw, "W15-OTHER,имя,ф,п,зарегистрирована,19.11.2026 00:00:00\n")
    assert chk(kw) == []


@pytest.mark.parametrize("rows,used,ok", [(1, 0, True), (2, 0, True), (3, 0, False), (2, 1, True), (2, 2, False), (1, 3, False)])
def test_rmax_2_and_reserve_3_sum_over_all_s_w15(tmp_path, rows, used, ok):
    """Условный план: res 3, rmax 2. Резерв — сумма rows всех ключей S.W15.* (разные команды), rows свыше rmax — отказ."""
    RG.use_wave("W15", plan(tmp_path))
    extra = {"S.W15.BD.registered": dict(n=N15, n_wide=NW15, rows=used)} if used else None
    kw = team15(world(tmp_path, extra=extra), "DR", ["W15-DR%d" % i for i in range(rows)])
    if ok:
        reg(kw)
        return
    refused(kw)


@pytest.mark.parametrize("name", ["no_w12_key", "w11_keys_only", "w12_key_n_1060", "w12_key_n_1061", "w12_key_wide_wrong", "other_key_above_base", "w12_and_w11_mixed"])
def test_base_of_w15_is_s_w12_keys_when_gt_and_it_unregistered(tmp_path, name):
    RG.use_wave("W15", plan(tmp_path))
    w = world(tmp_path, w12=name not in ("no_w12_key", "w11_keys_only"))
    cp = keys(w)
    if name == "w11_keys_only":      # мутант «откат не на S.W12.*» принял бы: S.W11.* уже равны базе плана W13
        cp["S.W11.Z.registered"] = dict(n=1059, n_wide=3850, rows=2)
    if name == "w12_and_w11_mixed":      # есть S.W12.* (1059 / 3850) и ключ S.W11 с N 1059 < 1061 — принимается (контроль слепоты)
        cp["S.W11.Z.registered"] = dict(n=1059, n_wide=3850, rows=2)
        w["ckpt"].write_text(dump(cp), encoding="utf-8")
        assert reg(team15(w)) == 1
        return
    three = lambda n, nw: {a: dict(n=n, n_wide=nw, rows=r) for a, r in (("S.W12.AG.registered", 4), ("S.W12.ME.registered", 3), ("S.W12.CL.registered", 2))}
    cp.update({"w12_key_n_1060": three(1060, 3861), "w12_key_n_1061": three(1061, 3863), "w12_key_wide_wrong": {"S.W12.AG.registered": dict(n=1059, n_wide=3791, rows=4)},
               "other_key_above_base": {"S.AA.registered": dict(n=1100, n_wide=3000)}}.get(name, {}))      # все S.W12.* с N W14 / W13: ключи базы обязаны быть 1059 / 3850 — отказ
    w["ckpt"].write_text(dump(cp), encoding="utf-8")
    refused(team15(w))


@pytest.mark.parametrize("bn,bw", [(1059, 3850), (1060, 3861), (1062, 3863), (1061, 3861), (1061, 3870)])
def test_plan_base_must_equal_n_of_w14_plan(tmp_path, bn, bw):
    """База плана W15 обязана быть N плана W14 (1061 / 3863): не N плана W13 (1060 / 3861), не база W13 и не их смесь; расхождение — отказ до записи."""
    RG.use_wave("W15", plan(tmp_path, "W15-N: base_n=%d base_nw=%d res=3 res_w=6 rmax=2\n" % (bn, bw)))
    refused(team15(world(tmp_path)))


def test_w12_eval_key_is_not_part_of_base_and_rk_absence_is_fine(tmp_path):
    RG.use_wave("W15", plan(tmp_path))
    w = world(tmp_path)
    assert "S.W12.RK.registered" not in keys(w) and "S.W12.AG.eval" in keys(w)
    assert reg(team15(w)) == 1


@pytest.mark.parametrize("text", [None, "# нет\n", "W14-N: base_n=1061 base_nw=3863 res=3 res_w=6 rmax=2\n", "W15-N: base_n=1061 base_nw=3863 res=3 res_w=6\n", "W15-N: base_n=1061 base_nw=3863 res=3 res_w=6 rmax=4\n"])
def test_w15_plan_without_valid_line_refuses_and_wave_stays(tmp_path, text):
    p = tmp_path / "W15_STAT_PLAN.md"
    if text is not None:
        p.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit):
        RG.use_wave("W15", p)
    assert RG.WAVE[0] == "W1" and RG.TEAMS == tuple("ABCDEF")


def test_real_w15_plan_base_equals_n_of_w14_plan_when_written():
    """Боевой план W15 пишет статистик; если он уже есть, его база обязана совпасть с N плана W14 (иначе регистрация отказывает по цепочке)."""
    p = ROOT / "docs/otchety/harj_struct/W15/W15_STAT_PLAN.md"
    if not p.exists() or "W15-N:" not in p.read_text(encoding="utf-8"):
        pytest.skip("W15_STAT_PLAN.md ещё не написан")
    n, nb, nw, wb, rmax, res = RG.W2.plan_n(wave="W15")
    assert (nb, wb) == RG.W2.plan_n(wave="W14")[0:3:2] and 1 <= rmax <= res


def test_unknown_wave_w16_refused(tmp_path):
    with pytest.raises(SystemExit):
        RG.use_wave("W16", plan(tmp_path, LINE15 + "\nW16-N: base_n=1064 base_nw=3869 res=2 res_w=4 rmax=2\n"))
    assert RG.WAVE[0] == "W1"


@pytest.mark.parametrize("other", ["A", "G", "I", "T", "E", "Z", "AG", "ME", "RK", "CL", "GT", "IT", "D", "R", "H", "W", "DRX", "dr", "RD", "DB"])
def test_foreign_and_substring_ids_refused_in_w15(tmp_path, other):
    """Команды прежних волн (в том числе GT, IT), одиночные буквы (части идентификаторов W15), подстроки и нижний регистр — не команды W15 (отказ до записи)."""
    w = world(tmp_path)
    o = _team(w, other, [other + "0"])
    RG.use_wave("W15", plan(tmp_path))
    refused(o)


def test_w15_ids_refused_in_other_waves(tmp_path):
    w = world(tmp_path)
    for x in ("DR", "WP"):
        with pytest.raises(SystemExit):
            reg(team15(w, x))      # W1
    for wave, line in (("W14", "W14-N: base_n=1060 base_nw=3861 res=1 res_w=2 rmax=1\n"), ("W13", "W13-N: base_n=1059 base_nw=3850 res=1 res_w=11 rmax=1\n"), ("W12", "W12-N: base_n=1045 base_nw=3795 res=14 res_w=55 rmax=4\n"), ("W2", "W2-N: base_n=933 base_nw=3571 res=48 res_w=96 rmax=12\n")):
        p = tmp_path / ("%s_STAT_PLAN.md" % wave)
        p.write_text(line, encoding="utf-8")
        RG.use_wave(wave, p)
        with pytest.raises(SystemExit):
            reg(team15(w, "BD"))
        RG.use_wave("W1")


def test_w13_and_w14_rows_still_registrable_after_w15_connected(tmp_path):
    """Подключение W15 не меняет N W13 / W14: GT (1060 / 3861) — от S.W12.*, IT (1061 / 3863) — от S.W12.* через одну пропущенную волну (SKIPPED W14 → W13)."""
    p13, p14 = tmp_path / "W13_STAT_PLAN.md", tmp_path / "W14_STAT_PLAN.md"
    p13.write_text("W13-N: base_n=1059 base_nw=3850 res=1 res_w=11 rmax=1\n", encoding="utf-8")
    p14.write_text("W14-N: base_n=1060 base_nw=3861 res=1 res_w=2 rmax=1\n", encoding="utf-8")
    RG.use_wave("W13", p13)
    kw = _team(world(tmp_path), "GT", ["W13-GT1"])
    assert reg(kw) == 1 and (keys(kw)["S.W13.GT.registered"]["n"], keys(kw)["S.W13.GT.registered"]["n_wide"]) == (1060, 3861)
    RG.use_wave("W14", p14)
    kw = _team(world(tmp_path), "IT", ["W14-IT1"])
    rewrite_reg(kw, lambda m: [r.update(role="main") for r in m["rows"]])
    assert reg(kw) == 1 and (keys(kw)["S.W14.IT.registered"]["n"], keys(kw)["S.W14.IT.registered"]["n_wide"]) == (1061, 3863)


def test_w15_manifest_is_a_list_wave_without_factorial_plan(tmp_path):
    """W15 — волна ≥ W4: списковые поля vs допустимы, факторный план (cell) и refit — нет."""
    RG.use_wave("W15", plan(tmp_path))
    w = world(tmp_path)
    ok = _team(w, "DR", ["W15-DR1", "W15-DR2"])
    rewrite_reg(ok, lambda m: [r.update(role=ro, **ex) for r, (ro, ex) in zip(m["rows"], (("main", {}), ("var", {"base": ["S-RCK", "W1-A"]})))])
    assert reg(ok) == 2
    w = world(tmp_path)
    bad = _team(w, "BD", ["W15-BD1", "W15-BD2"])
    rewrite_reg(bad, lambda m: [r.update(role=ro, **ex) for r, (ro, ex) in zip(m["rows"], (("main", {"cell": "11"}), ("fac", {"cell": "10"})))])
    with pytest.raises(SystemExit):
        reg(bad)
    refit = _team(w, "SV", ["W15-SV1"])
    rewrite_reg(refit, lambda m: [r.update(role="main", refit="S-RCK") for r in m["rows"]])
    with pytest.raises(SystemExit):
        reg(refit)


# ---- охрана (guard) ----

@pytest.fixture
def guarded(tmp_path, monkeypatch):
    t = tmp_path
    for w in ["W%d" % i for i in range(1, 16)]:
        (t / "data/regen/harj_struct" / w / "x").mkdir(parents=True)
        (t / "data/regen/harj_struct" / w / "x" / "r.parquet").write_bytes(w.encode())
        (t / "docs/otchety/harj_struct" / w).mkdir(parents=True)
        (t / "docs/otchety/harj_struct" / w / "SUMMARY.csv").write_text(w)
    (t / "models_v2/s18").mkdir(parents=True)
    mods = ["w1_eval", "wa_core", "wo_core", "wp_core", "wq_core", "wr_core", "ws_core", "wt_core", "wu_core", "wv_core", "wx_core", "wy_core", "wz_core"] + ["w%s_free" % x.lower() for x in OLD_IDS + GT_IDS + IT_IDS + IDS]
    for m in mods:
        (t / "models_v2/s18" / (m + ".py")).write_text("x = 1\n")
    for a, v in (("ROOT", t), ("H", t / "data/regen"), ("DIRS", []), ("FILES", [])):
        monkeypatch.setattr(G, a, v)
    return t


def _check_w15(s):
    res = lambda w: "data/regen/harj_struct/%s/x/r.parquet" % w
    doc = lambda w: "docs/otchety/harj_struct/%s/SUMMARY.csv" % w
    assert all(res("W%d" % i) in s and doc("W%d" % i) in s for i in range(1, 15)) and res("W15") not in s and doc("W15") not in s
    assert all("models_v2/s18/w%s_core.py" % m in s for m in "opqrstuvxyz") and all("models_v2/s18/w%s_free.py" % m in s for m in ("ag", "me", "rk", "cl", "gt", "it"))
    assert not any("models_v2/s18/w%s_free.py" % x.lower() in s for x in IDS)


def test_snapshot_w15_guards_w1_to_w14_incl_gt_it_modules_but_not_own_wave(guarded):
    G.WAVE[0] = "W15"
    _check_w15(set(G.snapshot()))


def test_mutation_earlier_le_instead_of_lt_is_caught(guarded, monkeypatch):
    def earlier_le(wave):
        k = int(wave[1:])
        ws = ["W1"] + [w for w in G.WAVE_TEAMS if int(w[1:]) <= k]       # мутант: `<` → `<=`
        mods = tuple(p for w in ws for p in (G.W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in G.WAVE_TEAMS[w])))
        return [d for w in ws for d in (G.H / "harj_struct" / w, G.ROOT / "docs/otchety/harj_struct" / w)], mods
    monkeypatch.setattr(G, "_earlier", earlier_le)
    G.WAVE[0] = "W15"
    with pytest.raises(AssertionError):
        _check_w15(set(G.snapshot()))


@pytest.mark.parametrize("what", [str(i) for i in range(1, 15)])
def test_compare_w15_catches_changes_in_w1_to_w14_but_not_own_dir(guarded, what):
    G.WAVE[0] = "W15"
    s = G.snapshot()
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what)).write_bytes(b"zz")
    assert G.compare(s, G.snapshot()) != []
    (guarded / ("data/regen/harj_struct/W%s/x/r.parquet" % what)).write_bytes(("W" + what).encode())
    (guarded / "data/regen/harj_struct/W15/x/r.parquet").write_bytes(b"own")
    assert G.compare(s, G.snapshot()) == []


@pytest.mark.parametrize("mod,caught", [("wq_core", True), ("wz_core", True), ("wag_free", True), ("wgt_free", True), ("wit_free", True)] + [("w%s_free" % x.lower(), False) for x in IDS])
def test_compare_w15_catches_change_in_earlier_modules_not_own_wave_teams(guarded, mod, caught):
    G.WAVE[0] = "W15"
    s = G.snapshot()
    (guarded / "models_v2/s18" / (mod + ".py")).write_text("x = 2\n")
    assert bool(G.compare(s, G.snapshot())) is caught


def test_guard_team_scan_main_and_paths(tmp_path, capsys):
    assert G.main(["--wave", "W15", "--team", "DR"]) in (0, 1) and capsys.readouterr().out.startswith("team DR:")
    for wave in ("W1", "W2", "W12", "W13", "W14"):
        assert G.main(["--wave", wave, "--team", "DR"]) == 1 and "∉" in capsys.readouterr().out
    for x in ("A", "I", "T", "GT", "IT", "AG", "CL", "DRX", "D", "R", "H"):
        assert G.main(["--wave", "W15", "--team", x]) == 1 and "∉" in capsys.readouterr().out
    assert G.main(["--wave", "W16"]) == 2
    d = tmp_path / "models_v2/s18"
    d.mkdir(parents=True)
    f = d / "wdr_m.py"
    f.write_text('def f(df):\n    df.to_parquet("data/regen/harj_struct/W15/DR/x.parquet")\n', encoding="utf-8")
    assert G.team_scan("DR", root=tmp_path) == []
    for w in ("W15/BD", "W15/D", "W14/IT", "W13/GT", "W12/AG", "W2/I", "W11/Z", "W6/Q"):
        f.write_text('def f(df):\n    df.to_parquet("data/regen/harj_struct/%s/x.parquet")\n' % w, encoding="utf-8")
        assert G.team_scan("DR", root=tmp_path) != [], w
    f.write_text("from models_v2.s18 import wdr_core\n", encoding="utf-8")
    assert G.team_scan("DR", root=tmp_path) == []      # своя команда
    f.write_text("from models_v2.s18 import wit_core\n", encoding="utf-8")
    assert G.team_scan("DR", root=tmp_path) == [], "модули прежних волн (IT, GT) — вход, импорт допустим"
    f.write_text("from models_v2.s18 import wbd_core\n", encoding="utf-8")
    assert G.team_scan("DR", root=tmp_path) != [], "модуль другой команды той же волны (BD) — запрещён"
    f.write_text("def f(df):\n    pass\n", encoding="utf-8")
    (d / "whw_m.py").write_text("x = 1\n", encoding="utf-8")
    assert G.team_scan("H", root=tmp_path) == ["нет модулей wh_*.py (скан пуст)"] and G.team_scan("HW", root=tmp_path) == [], "скан команды H (W2) не подхватывает `whw_*`"


# ---- очередь ----

@pytest.fixture
def q(tmp_path, monkeypatch):
    base = tmp_path / "W1"
    for a, v in (("BASE", base), ("LOG", base / "queue.log"), ("SLOTS", base / ".slots"), ("ROOT", tmp_path)):
        monkeypatch.setattr(Q, a, v)
    monkeypatch.setattr(Q, "refuse_reason", lambda path=None: "")
    return dict(cmd=[sys.executable, "-c", "pass"])


def test_queue_w15_ids_only_with_wave_w15(q):
    for x in IDS:
        assert all(Q.run(x, 1, 4, 0.0, q["cmd"], w) == 3 for w in ("W1", "W2", "W8", "W12", "W13", "W14", "W16")), x
        assert Q.run(x, 1, 4, 0.0, q["cmd"], "W15") == 0 and ("\t%s\t" % x) in Q.LOG.read_text(encoding="utf-8")
    assert Q.main(["run", "--team", "SV", "--threads", "1", "--wave", "W15", "--"] + q["cmd"]) == 0
    assert Q.main(["run", "--team", "SV", "--threads", "1", "--"] + q["cmd"]) == 3


def test_queue_substrings_and_other_teams_refused_in_w15(q):
    """Точное сравнение: «I», «T», «H», «R» (части идентификаторов и команды прежних волн), GT, IT, AG, CL — не команды W15; команды W1 (A…F, в том числе «D», «B» — части идентификаторов) очередь принимает при любой волне — прежнее поведение."""
    assert all(Q.run(x, 1, 4, 0.0, q["cmd"], "W15") == 3 for x in ("I", "T", "H", "R", "W", "GT", "IT", "AG", "ME", "CL", "DRX", "dr", "RD", "Z", "X"))
    assert all(Q.run(x, 1, 4, 0.0, q["cmd"], "W15") == 0 for x in ("A", "B", "D"))


# ---- заморозка допусков прежних волн ----

def test_a_frozen_allows_w15_line_and_infra_patches_in_current_file():
    import test_s18_wq_ver as V
    raw = (V.ROOT / V.W2).read_text(encoding="utf-8")
    assert '"W15": ("DR", "BD"' in raw and '"W15": "W14"' in raw      # строка волны и таблица на месте (иначе тест слеп)
    V.a_frozen(texts={V.W2: raw.encode("utf-8")})
    h = lambda b: hashlib.sha256(b).hexdigest()
    tab = lambda lo: next(ln for ln in V.strip_later_waves(raw.encode("utf-8"), 2, lo).decode("utf-8").splitlines() if ln.startswith("WAVE_TEAMS = "))
    assert h(V.strip_later_waves(raw.encode("utf-8"), 2, 15)) != h(raw.encode("utf-8")) and '"W15"' not in tab(15) and '"W14"' in tab(15) and '"W14"' not in tab(14)
    r15 = V.undo_patches(raw.encode("utf-8"), V.W2, V.PATCHES_W15).decode("utf-8")
    assert 'SKIPPED = {"W14": "W13"}      #' in r15 and "while cur in SKIPPED" not in r15      # две пары W15 откатываются целиком — остаётся состояние W14
    assert V.undo_patches(r15.encode("utf-8"), V.W2, V.PATCHES_W14).decode("utf-8").count("SKIPPED") == 0


@pytest.mark.parametrize("bad", ["while cur in SKIPPED and not any|if cur in SKIPPED and not any", "if exp != (n_s, nw_s):|if False:", "pv, exp, cur = PREV[sk], (nb_s, wb_s), sk|pv, exp, cur = PREV[sk], (nb, wb), sk", "SKIPPED = {\"W14\": \"W13\", \"W15\": \"W14\"}|SKIPPED = {\"W14\": \"W13\", \"W15\": \"W13\"}"])
def test_a_frozen_catches_other_edit_of_w15_body(bad):
    """Допуски W6…W12 (класс № 193/195): допустимы только точные пары W12 / W14 / W15; любая иная правка тела `w2_n` и таблицы `SKIPPED` — красный."""
    import test_s18_wq_ver as V
    old, new = bad.split("|")
    raw = (V.ROOT / V.W2).read_text(encoding="utf-8")
    assert raw.count(old) == 1
    with pytest.raises(AssertionError):
        V.a_frozen(texts={V.W2: raw.replace(old, new).encode("utf-8")})


def test_gt_freeze_has_exactly_one_legal_divergence_w1_reg_w2():
    """GT закрыт и не правится: единственное расхождение `GT/FREEZE.json` — sha `models_v2/s18/w1_reg_w2.py` (W14, W15); прочие файлы эталона совпадают."""
    fr = json.loads((ROOT / "docs/otchety/harj_struct/GT/FREEZE.json").read_text(encoding="utf-8"))["sha256"]
    ref = {**fr["files"], **fr["closure"]}
    diff = sorted(k for k, v in ref.items() if hashlib.sha256((ROOT / k).read_bytes()).hexdigest() != v)
    assert diff == ["models_v2/s18/w1_reg_w2.py"], diff


def test_zz_real_files_untouched_by_this_module():
    assert _real_state() == REAL0
