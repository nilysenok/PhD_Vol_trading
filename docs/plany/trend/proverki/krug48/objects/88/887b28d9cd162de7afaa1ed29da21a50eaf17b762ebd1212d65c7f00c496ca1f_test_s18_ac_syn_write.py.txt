"""AC-SYN-T, тестировщик: запись `ac_syn.write` (S_AC_SPEC разд. 5.8, 7; GATES_AC Y.G1, Y.G3): отказы — ДО первой записи и до пула (№ 174/186), sha модулей «до» ≠ «после» — отказ без записи (AC-M10),
проверочный сид без флага — отказ, R ≠ `S.AC.TUNE.R` — отказ, флаг ставит только пул `run`. Всё на копиях в tmp (`s18_ac_syn_write_env.Env`), пул подменён `FakePool` (повторы построены, расчёта нет).
Честная запись: ключ слиянием (чужие ключи побитно те же), формат indent 1 + sort_keys, `sha_before == sha_after == FREEZE`, 5·R задач (S-weak′ на тех же R, AC-M29). Боевые CHECKPOINT и CSV — sha до/после."""
import ast
import inspect
import json

import pytest

import s18_ac_syn_helpers as H
from s18_ac_syn_write_env import R, Env, FakePool


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    H.restore()


@pytest.fixture(scope="module")
def closure():
    return H.freeze().modules()


@pytest.fixture()
def mk(tmp_path, monkeypatch, closure):
    real = (H.sha(H.CKPT), H.sha(H.TRIALS), H.CSV_TUNE.read_bytes() == H.CSV_TUNE.read_bytes())
    made = []

    def f(mutate_cp=None, mod=None):
        e = Env(tmp_path, monkeypatch, closure, mutate_cp)
        e.S = e.patch(mod or H.syn())
        made.append(e)
        return e
    yield f
    for e in made:
        e.close()
    assert (H.sha(H.CKPT), H.sha(H.TRIALS)) == real[:2]        # боевые файлы не тронуты


def test_honest_write_merges_key_and_records_sha_before_after_equal_freeze(mk):
    e = mk()
    base = dict(e.cp)
    key = e.S.write()
    txt = e.ck.read_text(encoding="utf-8")
    cp = json.loads(txt)
    assert txt == e.RR._dump(cp) and txt == json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False)
    assert {k: v for k, v in cp.items() if k != "S.AC.SYN"} == base and cp["S.AC.SYN"] == json.loads(json.dumps(key))
    fr = base["S.AC.FREEZE"]
    ref = {**fr["modules"], **fr["specs"]}
    assert key["sha_before"] == key["sha_after"] == ref and key["R"] == R and key["seeds"] == [20261114, 271, 2] and key["admitted"] is True
    assert key["csv_sha256"] == H.sha(e.csv) and key["thresholds"] == dict(share_min=0.10, null_min_pct=-0.15) and key["weak"]["status"] == "диагностика (Ж-272)"
    assert [t[2] for t in FakePool.tasks] == ["valid"] * (5 * R) and {t[0] for t in FakePool.tasks} == {"mem", "int", "null", "rob", "weak"}
    assert sorted({t[1] for t in FakePool.tasks if t[0] == "weak"}) == list(range(R))             # AC-M29: S-weak′ на тех же R повторах
    assert len(FakePool.created) == 1 and FakePool.created[0]["initializer"] is e.S._init and FakePool.created[0]["initargs"] == (True,)
    assert e.AC._flag["valid"] is False and e.before_flag is False                                # в главном процессе флаг не ставился
    assert e.S.write.__name__ == "write" and FakePool.fn is e.S._task


@pytest.mark.parametrize("what", ["no_freeze", "freeze_sha", "freeze_R", "freeze_seed", "or_verdict", "tune_n1", "no_tune", "syn_exists", "format"])
def test_refusals_come_before_pool_and_before_any_write(mk, what):
    def mut(cp):
        {"no_freeze": lambda: cp.pop("S.AC.FREEZE"), "freeze_sha": lambda: cp["S.AC.FREEZE"]["modules"].update({sorted(cp["S.AC.FREEZE"]["modules"])[0]: "0" * 64}),
         "freeze_R": lambda: cp["S.AC.FREEZE"].update(R=64), "freeze_seed": lambda: cp["S.AC.FREEZE"]["seeds"].update(valid=[20261114, 271, 1]),
         "or_verdict": lambda: cp["S.AC.OR"].update(verdict="AC-DEC-0п"), "tune_n1": lambda: cp["S.AC.TUNE"].update(n1_ok=False), "no_tune": lambda: cp.pop("S.AC.TUNE"),
         "syn_exists": lambda: cp.update({"S.AC.SYN": {"admitted": False}}), "format": lambda: None}[what]()
    e = mk(mut)
    if what == "format":
        e.ck.write_text(json.dumps(json.loads(e.ck.read_text(encoding="utf-8")), indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    before = e.sha()
    with pytest.raises(SystemExit):
        e.S.write()
    assert FakePool.created == [] and e.untouched(before) and e.AC._flag["valid"] is False


def test_R_not_equal_to_tune_R_is_refused_for_pre_and_run(mk):
    e = mk()
    assert e.S.pre(R, e.cp) == [] and any("R =" in b for b in e.S.pre(R - 1, e.cp)) and any("R =" in b for b in e.S.pre_in(R + 1, e.cp))
    with pytest.raises(SystemExit):
        e.S.run(R - 1)
    assert FakePool.created == []


def test_sha_of_module_changed_during_count_refuses_without_write(mk, monkeypatch):
    e = mk()
    calls = []
    real = e.AF.sha_now

    def sha_now(fr):
        out = real(fr)
        calls.append(1)
        if len(calls) >= 2:                                      # «после» расчёта: один модуль правили (Y.G3, AC-M10)
            out = dict(out, **{sorted(out)[0]: "f" * 64})
        return out
    monkeypatch.setattr(e.AF, "sha_now", sha_now)
    monkeypatch.setattr(e.AF, "problems", lambda fr, cp, closure=None: [])      # `pre` молчит: отказ обязан дать независимая сверка sha_before ≠ sha_after
    before = e.sha()
    with pytest.raises(SystemExit):
        e.S.write()
    assert len(calls) == 2 and len(FakePool.created) == 1 and e.untouched(before)


def test_freeze_broken_after_last_repeat_refuses_without_write(mk, monkeypatch):
    e = mk()
    real, n = e.AF.problems, []
    monkeypatch.setattr(e.AF, "problems", lambda fr, cp, closure=None: n.append(1) or (real(fr, cp, closure) if len(n) == 1 else ["sha модуля ≠ FREEZE"]))
    before = e.sha()
    with pytest.raises(SystemExit):
        e.S.write()
    assert len(FakePool.created) == 1 and e.untouched(before)    # пул отработал, а запись отказана


@pytest.mark.parametrize("what", ["n1", "bad_calls", "leaked", "few_repeats", "ckpt_changed"])
def test_bad_results_stop_before_csv_and_key(mk, what):
    e = mk()
    before = e.sha()
    if what == "n1":
        FakePool.tweak = lambda o: o["bad"].append("mem AM r=0: Н.1") if (o["scen"], o["r"]) == ("mem", 0) else None
    elif what == "bad_calls":
        FakePool.tweak = lambda o: o.update(bad_calls=1) if o["scen"] == "weak" else None
    elif what == "leaked":
        FakePool.tweak = lambda o: o.update(leaked=1) if (o["scen"], o["r"]) == ("null", 5) else None
    elif what == "few_repeats":
        orig = FakePool.imap_unordered
        FakePool.imap_unordered = lambda self, fn, tasks: (o for i, o in enumerate(orig(self, fn, tasks)) if i != 7)
    else:
        def touch():
            c = json.loads(e.ck.read_text(encoding="utf-8"))
            c["S.AC.EXTRA"] = 1
            e.ck.write_text(e.RR._dump(c), encoding="utf-8")
        FakePool.side = touch
        before = None
    try:
        with pytest.raises(SystemExit):                  # потерянный повтор: отказ `emit` до `derive`, ничего не записано
            e.S.write()
    finally:
        if what == "few_repeats":
            FakePool.imap_unordered = orig
    assert not e.csv.exists() and "S.AC.SYN" not in json.loads(e.ck.read_text(encoding="utf-8")) and not e.ck.with_suffix(".json.tmp").exists()
    if before:
        assert e.sha() == before


def test_validation_seed_without_flag_is_refused_everywhere(mk):
    e = mk()
    for call in (lambda: e.AC.z_of("valid", 0), lambda: e.AC.world_rep("mem", "valid", 0), lambda: e.S.one(("mem", 0)), lambda: e.S.one(("weak", 0), "valid")):
        with pytest.raises(SystemExit):
            call()
    assert e.AC._flag["valid"] is False


def test_flag_is_set_only_from_init_called_only_by_run():
    src = ast.parse(inspect.getsource(H.syn()))
    fns = [f for f in ast.walk(src) if isinstance(f, ast.FunctionDef)]
    assert [f.name for f in fns for n in ast.walk(f) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "set_valid_flag"] == ["_init"]
    assert [f.name for f in fns if f.name != "_init" and any(isinstance(n, ast.Name) and n.id == "_init" for n in ast.walk(f))] == ["run"]
    text = inspect.getsource(H.syn())
    assert "pick_R" not in text and "S.AC.TUNE" in text and text.count("TUNE_KEY") >= 3      # R берётся из ключа, не выбирается здесь (AC-M7)
