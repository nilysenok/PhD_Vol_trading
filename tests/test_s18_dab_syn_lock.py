"""AB, Т-Б (не автор): заморозка, замок и допуск `dab_syn_chk` (CARD разд. 8; `--lock-test`). Пути FREEZE / ADMIT / LOCK — tmp_path; `_shas`, `snapshot`, `syn` подменены управляемыми заглушками; боевые
`AB/FREEZE.json`, `ADMIT.*` не создаются (сторож-снимок `guard`; не вызываются ни `--freeze`, ни `--admit`, ни `--lock-test` на боевом корне).
Проверяется: отказ без FREEZE до замка; sha ≠ FREEZE ПО КАЖДОМУ файлу, входу и модулю (мутант `{**files, **closure}` № 192) до замка; новые и исчезнувшие ключи (снимок по объединению, № 204 б);
замок до расчёта; повтор при замке / результате — отказ до расчёта; исключение в середине оставляет замок; повторная заморозка отказана; пути по умолчанию не связаны при определении (№ 204 в);
`lock_test` как инструмент ловит мутанты `admit` / `freeze`. Мутанты — копии `dab_syn_chk` (`s18_dab_helpers.mutant`). Реальная `lock_test` — `DAB_SLOW=1`, пути в scratchpad."""
from __future__ import annotations

import copy
import inspect
import json
import os
from pathlib import Path

import pytest

import s18_dab_helpers as H
import s18_dab_syn_helpers as S
from models_v2.s18 import dab_syn_chk as CK

guard = S.guard
SHAS = {"files": {"dab_core.py": "x1", "f1": "a1"}, "inputs": {"i1": "p1"}, "closure": {"m1": "q1", "dab_core.py": "x1"}}
CFG_T = dict(w0=(49935, 49936), wab=(49937,), wa=(), wb=(), wc=(), wabm=())
TB = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/tb")


class Env:
    def __init__(self, M, tmp: Path):
        self.M, self.tmp = M, tmp
        self.out, self.lock, self.frz = tmp / "ADMIT.json", tmp / "ADMIT.lock", tmp / "FREEZE.json"
        self.calls, self.syn_args, self.shas, self.snap = [], [], copy.deepcopy(SHAS), {"k": "v"}
        M._shas = lambda: copy.deepcopy(self.shas)
        M.snapshot = lambda outd, skip: dict(self.snap)
        M.syn = lambda cfg, admit=False: (self.syn_args.append(admit) or ([], {"w0_j": {"b8": 0.0}, "wab": {}}))

    def pre(self, fail=None):
        def f():
            self.calls.append(self.lock.exists())
            return {"x": [fail]} if fail else {}
        return f

    def admit(self, **kw):
        return self.M.admit(CFG_T, self.out, self.lock, self.frz, pre=kw.get("pre") or self.pre())

    def tamper(self, grp: str, key: str, val):
        rec = json.loads(self.frz.read_text(encoding="utf-8"))
        if val is None:
            rec["sha256"][grp].pop(key, None)
        else:
            rec["sha256"][grp][key] = val
        self.frz.write_text(json.dumps(rec), encoding="utf-8")


def untouched(e: Env, what: str) -> None:
    assert not e.lock.exists() and not e.out.exists() and e.calls == [] and e.syn_args == [], "замок или расчёт: " + what


def a_no_freeze(e: Env) -> None:
    assert S.refused(e.admit), "допуск без FREEZE не отказан"
    untouched(e, "без FREEZE")


def a_tamper(e: Env) -> None:
    """sha ≠ FREEZE по каждому файлу / входу / модулю; ключ, дублированный в files и closure (подмена files скрыта слиянием); новый и исчезнувший ключ."""
    for grp, key, val in (("files", "f1", "0" * 64), ("inputs", "i1", "0" * 64), ("closure", "m1", "0" * 64), ("files", "dab_core.py", "0" * 64), ("closure", "dab_core.py", "0" * 64),
                          ("files", "f1", None), ("closure", "m1", None)):
        e.M.freeze(e.frz, e.out, e.lock)
        e.tamper(grp, key, val)
        assert S.refused(e.admit), "подмена %s/%s не отказана" % (grp, key)
        untouched(e, "подмена %s/%s" % (grp, key))
        e.frz.unlink()
    e.M.freeze(e.frz, e.out, e.lock)
    for grp, key in (("closure", "new_module.py"), ("inputs", "new_input"), ("files", "new_file")):
        e.shas[grp][key] = "n1"
        assert S.refused(e.admit), "новый ключ %s/%s не отказан" % (grp, key)
        untouched(e, "новый ключ %s" % key)
        e.shas[grp].pop(key)
    for grp, key in (("closure", "m1"), ("inputs", "i1"), ("files", "f1")):
        old = e.shas[grp].pop(key)
        assert S.refused(e.admit), "исчезнувший ключ %s/%s не отказан" % (grp, key)
        untouched(e, "исчезнувший ключ %s" % key)
        e.shas[grp][key] = old


def a_order(e: Env) -> None:
    e.M.freeze(e.frz, e.out, e.lock)
    assert e.admit() == 0
    assert e.calls == [True] and e.syn_args == [True], "замок существовал к началу расчёта; syn с admit=True"
    lk, r = json.loads(e.lock.read_text(encoding="utf-8")), json.loads(e.out.read_text(encoding="utf-8"))
    assert lk["v"] == "dab-lock-1" and lk["seeds"]["w0"] == [49935, 49936] and lk["seeds"]["wa"] == [] and set(lk["sha256"]) == {"files", "inputs", "closure"}
    assert r["v"] == "dab-admit-1" and r["admitted"] is True and r["read_only"] is True and r["fail"] == {} and "w0_j" in r["result"]


def a_repeat(e: Env) -> None:
    e.M.freeze(e.frz, e.out, e.lock)
    assert e.admit() == 0
    n = len(e.calls)
    assert S.refused(e.admit) and len(e.calls) == n, "повтор при замке и результате"
    e.out.unlink()
    assert S.refused(e.admit) and len(e.calls) == n, "повтор при замке без результата"
    e.lock.unlink()
    e.out.write_text("{}", encoding="utf-8")
    assert S.refused(e.admit) and len(e.calls) == n, "повтор при результате без замка"
    assert not e.lock.exists()


def a_freeze_once(e: Env) -> None:
    e.M.freeze(e.frz, e.out, e.lock)
    before = e.frz.read_text(encoding="utf-8")
    assert S.refused(lambda: e.M.freeze(e.frz, e.out, e.lock)) and e.frz.read_text(encoding="utf-8") == before
    e.frz.unlink()
    for keep in (e.out, e.lock):
        keep.write_text("x", encoding="utf-8")
        assert S.refused(lambda: e.M.freeze(e.frz, e.out, e.lock)) and not e.frz.exists(), "заморозка при %s" % keep.name
        keep.unlink()


def a_exception(e: Env) -> None:
    e.M.freeze(e.frz, e.out, e.lock)

    def boom():
        raise RuntimeError("исключение в середине допуска (подложено)")
    with pytest.raises(RuntimeError):
        e.admit(pre=boom)
    assert e.lock.exists() and not e.out.exists(), "замок снят или результат записан после исключения"
    assert S.refused(e.admit) and e.calls == [], "повтор после исключения не отказан до расчёта"


def a_readonly(e: Env) -> None:
    """Снимок по объединению ключей (№ 204 б): изменение, новый и исчезнувший ключ во время допуска делают `read_only` ложью и `admitted` ложью."""
    for what, change in (("изменён", lambda s: s.update(k="w")), ("новый", lambda s: s.update(new="x")), ("исчез", lambda s: s.pop("k"))):
        e.M.freeze(e.frz, e.out, e.lock)
        e.M.syn = lambda cfg, admit=False, ch=change: (ch(e.snap), ([], {}))[1]
        assert e.admit() == 1 and json.loads(e.out.read_text(encoding="utf-8"))["read_only"] is False, "ключ %s не заметен" % what
        assert json.loads(e.out.read_text(encoding="utf-8"))["admitted"] is False
        for p in (e.out, e.lock, e.frz):
            p.unlink()
        e.snap = {"k": "v"}


def a_fail(e: Env) -> None:
    e.M.freeze(e.frz, e.out, e.lock)
    e.M.syn = lambda cfg, admit=False: (["A-CO: провал"], {})
    assert e.admit() == 1
    r = json.loads(e.out.read_text(encoding="utf-8"))
    assert r["admitted"] is False and r["fail"] == {"syn": ["A-CO: провал"]} and e.lock.exists(), "провал не снимает замок и записан"
    e.out.unlink()
    assert S.refused(e.admit)


def a_pre_fail(e: Env) -> None:
    e.M.freeze(e.frz, e.out, e.lock)
    assert e.admit(pre=e.pre("pre: красный")) == 1 and json.loads(e.out.read_text(encoding="utf-8"))["admitted"] is False


def a_defaults(e: Env) -> None:
    """№ 204 в: ни у одной функции записи путь по умолчанию не связан при определении (боевые пути)."""
    for f, names in ((e.M.freeze, ("path", "out", "lock")), (e.M.admit, ("out", "lock", "frz")), (e.M.frozen_bad, ("path",))):
        ps = inspect.signature(f).parameters
        assert all(ps[n].default is inspect.Parameter.empty for n in names), "%s: путь по умолчанию" % f.__name__
    assert e.M.OUTD not in Path(str(e.M.SCR)).parents and e.M.SCR != e.M.OUTD and H.ROOT not in e.M.SCR.parents, "lock-test пишет не в scratchpad"


PROC = dict(no_freeze=a_no_freeze, tamper=a_tamper, order=a_order, repeat=a_repeat, freeze_once=a_freeze_once, exception=a_exception, readonly=a_readonly, fail=a_fail, pre_fail=a_pre_fail, defaults=a_defaults)


def run(M, name: str, tmp: Path) -> None:
    PROC[name](Env(M, tmp))


@pytest.mark.parametrize("name", list(PROC))
def test_honest_process(name, tmp_path):
    run(H_copy("honest_" + name), name, tmp_path)


def H_copy(tag: str):
    """Честная копия `dab_syn_chk`: заглушки ставятся на копию, а не на боевой модуль."""
    return H.mutant([], tag, "dab_syn_chk")


ADM = "    ro = snapshot(out.parent, (out.name, lock.name, frz.name)) == before\n"
MUT = {
    "admit_without_freeze_check": ("no_freeze", [("    if fb:\n", "    if False:\n")]),
    "frozen_merged_dict_n192": ("tamper", [('    return ["%s: %s ≠ FREEZE" % (g, k) for g in ("files", "inputs", "closure") for k in sorted(set(fr.get(g, {})) | set(now[g])) if fr.get(g, {}).get(k) != now[g].get(k)]',
                                             '    fm, nm = {**fr.get("files", {}), **fr.get("closure", {}), **fr.get("inputs", {})}, {**now["files"], **now["closure"], **now["inputs"]}\n'
                                             '    return ["%s ≠ FREEZE" % k for k in sorted(set(fm) | set(nm)) if fm.get(k) != nm.get(k)]')]),
    "frozen_only_old_keys": ("tamper", [("sorted(set(fr.get(g, {})) | set(now[g]))", "sorted(set(fr.get(g, {})))")]),
    "frozen_only_new_keys": ("tamper", [("sorted(set(fr.get(g, {})) | set(now[g]))", "sorted(set(now[g]))")]),
    "lock_after_calc": ("order", [('    lock.write_text(json.dumps({"v": "dab-lock-1"', '    (lambda *a, **k: None)(json.dumps({"v": "dab-lock-1"'), ("    b, res = syn(cfg, admit=True)\n", '    b, res = syn(cfg, admit=True)\n    lock.write_text("x")\n')]),
    "repeat_lock_only_allowed": ("repeat", [('    if out.exists() or lock.exists():\n        raise SystemExit("%s или %s уже есть — допуск один', '    if out.exists():\n        raise SystemExit("%s или %s уже есть — допуск один')]),
    "repeat_result_only_allowed": ("repeat", [('    if out.exists() or lock.exists():\n        raise SystemExit("%s или %s уже есть — допуск один', '    if lock.exists():\n        raise SystemExit("%s или %s уже есть — допуск один')]),
    "lock_removed_on_exception": ("exception", [("    bad = (pre or PR.pre)()\n", "    try:\n        bad = (pre or PR.pre)()\n    except BaseException:\n        lock.unlink()\n        raise\n")]),
    "freeze_overwrites": ("freeze_once", [("    if path.exists() or out.exists() or lock.exists():", "    if False:")]),
    "freeze_ignores_lock_and_result": ("freeze_once", [("    if path.exists() or out.exists() or lock.exists():", "    if path.exists():")]),
    "readonly_only_old_keys": ("readonly", [(ADM, "    ro = all(snapshot(out.parent, (out.name, lock.name, frz.name)).get(k) == v for k, v in before.items())\n")]),
    "readonly_only_new_keys": ("readonly", [(ADM, "    ro = all(before.get(k) == v for k, v in snapshot(out.parent, (out.name, lock.name, frz.name)).items())\n")]),
    "readonly_not_in_admitted": ("readonly", [(ADM + "    ok = ro and not any(bad.values())\n", ADM + "    ok = not any(bad.values())\n")]),
    "syn_fail_not_recorded": ("fail", [("    bad[\"syn\"] = b\n", "    bad[\"syn\"] = []\n")]),
    "freeze_default_battle_paths": ("defaults", [("def freeze(path: Path, out: Path, lock: Path) -> dict:", "def freeze(path: Path = FREEZE, out: Path = ADMIT, lock: Path = LOCK) -> dict:")]),
    "admit_default_battle_paths": ("defaults", [("def admit(cfg: dict, out: Path, lock: Path, frz: Path, pre=None) -> int:", "def admit(cfg: dict, out: Path = ADMIT, lock: Path = LOCK, frz: Path = FREEZE, pre=None) -> int:")]),
    "frozen_bad_default_battle_path": ("defaults", [("def frozen_bad(path: Path) -> list:", "def frozen_bad(path: Path = FREEZE) -> list:")]),
    "lock_test_in_battle_dir": ("defaults", [('SCR = Path("', "SCR = OUTD; _unused = Path(\"")]),
}


@pytest.mark.parametrize("tag", list(MUT))
def test_mutant_caught(tag, tmp_path):
    name, pairs = MUT[tag]
    m = H.mutant(pairs, "lk_" + tag, "dab_syn_chk")
    try:
        run(m, name, tmp_path)
    except (AssertionError, SystemExit):
        return
    raise AssertionError("мутант %s не пойман" % tag)


def lt_env(M, tmp: Path) -> Env:
    """`lock_test()` на заглушках: SCR / FREEZE / ADMIT / LOCK — в tmp; боевые не трогаются."""
    e = Env(M, tmp)
    M.SCR, M.FREEZE, M.ADMIT, M.LOCK = tmp / "scr", tmp / "live" / "FREEZE.json", tmp / "live" / "ADMIT.json", tmp / "live" / "ADMIT.lock"
    return e


def test_lock_test_honest_on_stubs(tmp_path):
    M = H_copy("lt_honest")
    lt_env(M, tmp_path)
    assert M.lock_test() == []
    assert (tmp_path / "scr" / "lock").is_dir() and not (tmp_path / "live").exists()


LT = ["admit_without_freeze_check", "lock_after_calc", "repeat_lock_only_allowed", "lock_removed_on_exception", "freeze_overwrites", "frozen_merged_dict_n192"]


@pytest.mark.parametrize("tag", LT)
def test_lock_test_as_tool_detects_admit_mutants(tag, tmp_path):
    """`--lock-test` как инструмент: мутант `admit` / `freeze` обязан дать провал внутри самого `lock_test` (либо отказ), не только в тестах процесса."""
    m = H.mutant(MUT[tag][1], "ltt_" + tag, "dab_syn_chk")
    lt_env(m, tmp_path)
    try:
        bad = m.lock_test()
    except (Exception, SystemExit):                                # noqa: BLE001 — мутант ломает последовательность отказов: сам инструмент падает = обнаружил
        return
    assert bad, "lock_test не поймал %s" % tag


def test_main_dispatch_does_not_run_real_admit_or_freeze(monkeypatch):
    calls = []
    monkeypatch.setattr(CK, "admit", lambda cfg, out, lock, frz, pre=None: calls.append(("admit", cfg, out, lock, frz)) or 0)
    monkeypatch.setattr(CK, "freeze", lambda path, out, lock: calls.append(("freeze", path, out, lock)) or {})
    assert CK.main([]) == 2 and calls == []
    assert CK.main(["--admit"]) == 0 and calls[-1] == ("admit", CK.CFG["admit"], CK.ADMIT, CK.LOCK, CK.FREEZE)
    assert CK.main(["--freeze"]) == 0 and calls[-1] == ("freeze", CK.FREEZE, CK.ADMIT, CK.LOCK)


def test_real_shas_closure_and_snapshot_honest():
    """Реальные `_shas`, `closure`, `snapshot` (чтение): все файлы заморозки существуют; замыкание содержит ядро, правило, генератор и входы; снимок воспроизводим и не включает GATES* / ADMIT* / FREEZE*."""
    sh = CK._shas()
    assert "нет" not in sh["files"].values() and "нет" not in sh["inputs"].values() and len(sh["files"]) == len(CK.FILES_FIX)
    cl = sh["closure"]
    assert all(k in cl for k in ("models_v2/s18/dab_core.py", "models_v2/s18/dab_rule.py", "models_v2/s18/dab_syn.py", "store_sha256")) and len(cl) > 40
    s1, s2 = CK.snapshot(CK.OUTD, (CK.ADMIT.name, CK.LOCK.name, CK.FREEZE.name)), CK.snapshot(CK.OUTD, (CK.ADMIT.name, CK.LOCK.name, CK.FREEZE.name))
    assert s1 == s2, [k for k in set(s1) | set(s2) if s1.get(k) != s2.get(k)]
    in_ab = [k for k in s1 if k.startswith(str(CK.OUTD))]
    assert in_ab and not any(Path(k).name.startswith(("GATES", "ADMIT", "FREEZE")) for k in in_ab) and "выходы AB существуют" in s1
    assert not (CK.FREEZE.exists() or CK.ADMIT.exists() or CK.LOCK.exists()), "боевые FREEZE / ADMIT.* не должны существовать"


@pytest.mark.skipif(os.environ.get("DAB_SLOW") != "1", reason="реальная `lock_test` (две реализации, ≈ 1–2 мин); DAB_SLOW=1")
def test_real_lock_test_in_scratchpad(monkeypatch):
    """Реальный `lock_test()` (seeds 49898 / 49899, `pre` заглушён внутри) с SCR в scratchpad теста: провалов нет, боевые FREEZE / ADMIT.* не созданы."""
    d = TB / "lock_real"
    monkeypatch.setattr(CK, "SCR", d)
    if (d / "lock").exists():
        for p in (d / "lock").glob("*"):
            p.unlink()
    assert CK.lock_test() == []
    assert not (CK.FREEZE.exists() or CK.ADMIT.exists() or CK.LOCK.exists())
