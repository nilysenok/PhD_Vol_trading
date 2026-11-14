"""AC-SYN-T, тестировщик: мутанты записи и отказов `ac_syn` (AC-M10 «sha модуля изменён», Y.G3, Y.G1, AC-M12/№ 174, AC-M29, флаг проверочного сида) — копии `ac_syn.py` с точечной правкой (tmp, не в sys.modules).
Для каждого мутанта задан сценарий, на котором честный код отказывает / ведёт себя иначе; `drive` возвращает подпись исхода (исключение, число созданных пулов, CSV, флаг, initargs, наборы задач, ключ в CHECKPOINT);
мутант обязан дать другую подпись (контроль силы, № 184). Стенд — `s18_ac_syn_write_env` (tmp, FakePool). Боевые файлы не тронуты (проверяет `mk`)."""
import json

import pytest

import s18_ac_syn_helpers as H
from s18_ac_syn_write_env import Env, FakePool
from test_s18_ac_syn_write import closure, mk  # noqa: F401  (фикстуры)

PRE1 = '    bad = pre(R)\n    if bad:\n        raise SystemExit("AC-SYN не запущен (5.8): %s" % bad)\n'
PRE2 = "    bad = pre(R)                                       # sha после последнего повтора: ничего ещё не записано"
MUT = {
    "no_pre_before_pool": ([(PRE1, "", 1)], "no_freeze"),
    "no_pre_after_pool": ([(PRE2, "    bad = []", 1)], "late_problems"),
    "sha_after_copied_from_before": ([("    sa = AF.sha_now(cp[FREEZE_KEY])", "    sa = sb", 1)], "sha_change"),
    "syn_exists_ignored": ([("    if KEY in cp:", "    if False:", 1)], "syn_exists"),
    "flag_set_in_main": ([("    R, started, sb =", "    AC.set_valid_flag(True)\n    R, started, sb =", 1)], "honest"),
    "initargs_false": ([("initargs=(True,)", "initargs=(False,)", 1)], "honest"),
    "bad_results_ignored": ([("    if bad or sb != sa or load() != cp:", "    if sb != sa or load() != cp:", 1)], "n1"),
    "ckpt_change_ignored": ([("    if bad or sb != sa or load() != cp:", "    if bad or sb != sa:", 1)], "ckpt_changed"),
    "weak_not_in_tasks": ([("for r in range(R) for s in SCENS]", 'for r in range(R) for s in SCENS if s != "weak"]', 1)], "honest"),
    "tune_set_instead_of_valid": ([('(s, r, "valid") for r', '(s, r, "tune") for r', 1)], "honest"),
}


def drive(mk, scen, mod):
    AF = H.freeze()
    real_sha, real_prob = _ORIG
    cnt = []
    mut_cp = {"no_freeze": lambda cp: cp.pop("S.AC.FREEZE"), "syn_exists": lambda cp: cp.update({"S.AC.SYN": {"admitted": False}})}.get(scen)
    e = mk(mutate_cp=mut_cp, mod=mod)
    if scen == "late_problems":
        e.mp.setattr(AF, "problems", lambda fr, cp, closure=None: cnt.append(1) or (real_prob(fr, cp, closure) if len(cnt) == 1 else ["sha модуля ≠ FREEZE"]))
    elif scen == "sha_change":
        e.mp.setattr(AF, "problems", lambda fr, cp, closure=None: [])        # изолируем независимую сверку `sha_before == sha_after` в `write` от `pre`
    else:
        e.mp.setattr(AF, "problems", real_prob)
    if scen == "sha_change":
        def sha_now(fr):
            cnt.append(1)
            out = real_sha(fr)
            return dict(out, **{sorted(out)[0]: "f" * 64}) if len(cnt) >= 2 else out
        e.mp.setattr(AF, "sha_now", sha_now)
    else:
        e.mp.setattr(AF, "sha_now", real_sha)
    if scen == "n1":
        FakePool.tweak = lambda o: o["bad"].append("Н.1") if (o["scen"], o["r"]) == ("mem", 0) else None
    if scen == "ckpt_changed":
        def touch():
            c = json.loads(e.ck.read_text(encoding="utf-8"))
            c["S.AC.EXTRA"] = 1
            e.ck.write_text(e.RR._dump(c), encoding="utf-8")
        FakePool.side = touch
    try:
        e.S.write()
        raised = None
    except (SystemExit, KeyError) as ex:
        raised = type(ex).__name__
    created = FakePool.created
    sig = (raised, len(created), e.csv.exists(), e.AC._flag["valid"], created[0]["initargs"] if created else None, tuple(sorted({t[0] for t in FakePool.tasks})),
           tuple(sorted({t[2] for t in FakePool.tasks})), "S.AC.SYN" in json.loads(e.ck.read_text(encoding="utf-8")) and scen != "syn_exists")
    e.close()
    FakePool.side = FakePool.tweak = None
    return sig


_ORIG = (H.freeze().sha_now, H.freeze().problems)


def test_honest_signatures_on_scenarios(mk):
    ok = drive(mk, "honest", None)
    assert ok[0] is None and ok[2] and ok[3] is False and ok[4] == (True,) and ok[5] == ("int", "mem", "null", "rob", "weak") and ok[6] == ("valid",) and ok[7]
    for scen in ("no_freeze", "late_problems", "sha_change", "syn_exists", "n1", "ckpt_changed"):
        s = drive(mk, scen, None)
        assert s[0] == "SystemExit" and not s[2] and not s[7], scen                 # отказ, CSV и ключа нет
    assert drive(mk, "sha_change", None)[1] == 1                                    # пул отработал, отказ — по `sha_before ≠ sha_after`, а не в `pre`
    assert drive(mk, "no_freeze", None)[1] == 0 and drive(mk, "syn_exists", None)[1] == 0     # до пула


@pytest.mark.parametrize("name", list(MUT))
def test_mutant_gives_different_outcome_from_honest(mk, tmp_path, name):
    edits, scen = MUT[name]
    (tmp_path / "m").mkdir(exist_ok=True)
    m = H.mutant("ac_syn", edits, tmp_path / "m")
    assert drive(mk, scen, m) != drive(mk, scen, None), "мутант %s не отличим от честного на сценарии %s" % (name, scen)
