"""UE, Т-Б (не автор): `due_syn_chk` и сторож seeds `due_syn` — заморозка, замок до расчёта, единственность допуска, сверка каждого sha до замка (в т. ч. общий ключ файлов и замыкания, № 192),
«только чтение» снимком по объединению ключей (№ 123, 204 б), пути по умолчанию не связаны при определении функции (№ 204 в), диспетчер `main`, наборы CFG, сторож 49600…49699 без `admit=True`.
`_shas`, `snapshot`, `syn` подменены управляемыми заглушками; пути FREEZE / ADMIT / LOCK — tmp_path (боевые не создаются, не вызывается ни `--freeze`, ни `--admit`, ни `--lock-test` на боевом корне).
Seeds допуска в расчёты не передаются: сторож проверяется вызовами, отказывающими до генерации (ловушка на `gen` / `KS`), и чистой `guard`. Мутанты — копии модулей в scratchpad ut_b/."""
from __future__ import annotations

import inspect
import json

import pytest

import s18_due_syn_helpers as H
from models_v2.s18 import due_syn as SY
from models_v2.s18 import due_syn_chk as C0
from models_v2.s18 import due_syn_pre as PR0

guard = H.guard
D = H.frame()
SHARED = "models_v2/s18/due_syn.py"
OTHER = "models_v2/s18/wf_data.py"
CFG_T = dict(null=(49470, 49472), ue=(49473,), rev=(), c=(), w0w=())


class Env:
    def __init__(self, M, tmp, mp=None):
        self.M, self.tmp, self.calls, self.syn_args = M, tmp, [], []
        self.reset()
        self.snap = {"реестр": "1", "rck": "2"}
        put = (lambda n, v: mp.setattr(M, n, v)) if mp else (lambda n, v: setattr(M, n, v))
        put("_shas", lambda: {"files": dict(self.files), "inputs": dict(self.inp), "closure": dict(self.clos)})
        put("snapshot", lambda outd=None, skip=(): dict(self.snap))
        put("syn", lambda cfg, admit=False: self.syn_args.append((cfg, admit)) or ([], {"null_x": {}, "ue": {}, "rev": {}}))
        self.out, self.lock, self.frz = tmp / "ADMIT.json", tmp / "ADMIT.lock", tmp / "FREEZE.json"

    def reset(self):
        self.files = {f: "f" * 64 for f in C0.FILES_FIX}
        self.inp = {f: "i" * 64 for f in C0.SHA_IN}
        self.clos = {SHARED: self.files[SHARED], OTHER: "c" * 64, "store_sha256": "s" * 64}

    def pre(self, ret=None, side=None):
        def f():
            self.calls.append(self.lock.exists())
            if side:
                side()
            return {} if ret is None else ret
        return f

    def admit(self, pre=None, cfg=None):
        return self.M.admit(cfg or CFG_T, self.out, self.lock, self.frz, pre=pre or self.pre())


def a_no_freeze(e):
    H.expect_refuse(lambda: e.admit(), "допуск без FREEZE")
    assert not e.lock.exists() and not e.out.exists() and e.calls == [] and e.syn_args == []


def a_tamper(e):
    e.M.freeze(e.frz, e.out, e.lock)
    tam = {"файл": lambda: e.files.__setitem__(C0.FILES_FIX[0], "x" * 64), "вход": lambda: e.inp.__setitem__(next(iter(e.inp)), "x" * 64),
           "замыкание": lambda: e.clos.__setitem__(OTHER, "x" * 64), "склад": lambda: e.clos.__setitem__("store_sha256", "x" * 64),
           "общий ключ (только файлы)": lambda: e.files.__setitem__(SHARED, "x" * 64), "общий ключ (только замыкание)": lambda: e.clos.__setitem__(SHARED, "x" * 64),
           "новый модуль в замыкании": lambda: e.clos.__setitem__("models_v2/s18/new_mod.py", "n" * 64), "модуль пропал из замыкания": lambda: e.clos.pop(OTHER)}
    for what, fn in tam.items():
        fn()
        H.expect_refuse(lambda: e.admit(), "допуск при подмене: " + what)
        assert not e.lock.exists() and e.calls == [] and e.syn_args == [], "замок или расчёт при подмене: " + what
        e.reset()
    rec = json.loads(e.frz.read_text(encoding="utf-8"))
    rec["sha256"]["files"][SHARED] = "0" * 64           # подмена в самом FREEZE по ключу, общему с замыканием (№ 192)
    e.frz.write_text(json.dumps(rec), encoding="utf-8")
    H.expect_refuse(lambda: e.admit(), "допуск при подмене sha в FREEZE (общий ключ)")
    assert not e.lock.exists() and e.calls == []


def a_order(e):
    e.M.freeze(e.frz, e.out, e.lock)
    assert e.admit() == 0 and e.calls == [True], "замок не существовал к началу расчёта: %s" % e.calls
    lk, r = json.loads(e.lock.read_text(encoding="utf-8")), json.loads(e.out.read_text(encoding="utf-8"))
    assert lk["v"] == "due-lock-1" and lk["seeds"]["null"] == [49470, 49472] and lk["seeds"]["rev"] == [] and set(lk["sha256"]) == {"files", "inputs", "closure"}
    assert r["v"] == "due-admit-1" and r["admitted"] is True and r["read_only"] is True and r["fail"] == {} and r["seeds"] == lk["seeds"]
    assert e.syn_args == [(CFG_T, True)], "допуск не передал admit=True и cfg в syn: %s" % e.syn_args


def a_repeat(e):
    e.M.freeze(e.frz, e.out, e.lock)
    e.admit()
    n = len(e.calls)
    H.expect_refuse(lambda: e.admit(), "повтор при замке и результате")
    e.out.unlink()
    H.expect_refuse(lambda: e.admit(), "повтор при одном замке")
    assert len(e.calls) == n and len(e.syn_args) == 1, "расчёт при повторе"


def a_freeze_once(e):
    e.M.freeze(e.frz, e.out, e.lock)
    first = e.frz.read_text(encoding="utf-8")
    H.expect_refuse(lambda: e.M.freeze(e.frz, e.out, e.lock), "повторная заморозка")
    assert e.frz.read_text(encoding="utf-8") == first
    for keep in (e.out, e.lock):
        if e.frz.exists():
            e.frz.unlink()
        keep.write_text("x", encoding="utf-8")
        H.expect_refuse(lambda: e.M.freeze(e.frz, e.out, e.lock), "заморозка при %s" % keep.name)
        assert not e.frz.exists()
        keep.unlink()


def a_exception(e):
    e.M.freeze(e.frz, e.out, e.lock)

    def boom():
        raise RuntimeError("исключение в середине допуска (подложено)")
    with pytest.raises(RuntimeError):
        e.admit(pre=boom)
    assert e.lock.exists() and not e.out.exists(), "замок снят или результат записан после исключения"
    H.expect_refuse(lambda: e.admit(), "повтор после исключения")


def a_readonly(e):
    e.M.freeze(e.frz, e.out, e.lock)
    rc = e.admit(pre=e.pre(side=lambda: e.snap.__setitem__("реестр", "изменён")))
    r = json.loads(e.out.read_text(encoding="utf-8"))
    assert rc == 1 and r["admitted"] is False and r["read_only"] is False, "запись в охраняемый файл не снимает допуск"


def a_newfile(e):
    """Объединение ключей до / после (№ 204 б): новый охраняемый файл снимает read_only."""
    e.M.freeze(e.frz, e.out, e.lock)
    rc = e.admit(pre=e.pre(side=lambda: e.snap.__setitem__("новый файл", "1")))
    r = json.loads(e.out.read_text(encoding="utf-8"))
    assert rc == 1 and r["admitted"] is False and r["read_only"] is False, "новый файл не снимает read_only"


def a_removed(e):
    e.M.freeze(e.frz, e.out, e.lock)
    rc = e.admit(pre=e.pre(side=lambda: e.snap.pop("rck")))
    assert rc == 1 and json.loads(e.out.read_text(encoding="utf-8"))["read_only"] is False, "удалённый охраняемый файл не снимает read_only"


def a_fail(e):
    e.M.freeze(e.frz, e.out, e.lock)
    e.M.syn = lambda cfg, admit=False: (["A-NZ UE-x: подложено"], {"ue": {}})
    rc = e.admit()
    r = json.loads(e.out.read_text(encoding="utf-8"))
    assert rc == 1 and r["admitted"] is False and "syn" in r["fail"], "провал условия допуска не закрывает допуск"
    assert e.lock.exists()


def a_pre_fail(e):
    e.M.freeze(e.frz, e.out, e.lock)
    assert e.admit(pre=e.pre(ret={"inputs": ["sha ≠"]})) == 1 and json.loads(e.out.read_text(encoding="utf-8"))["admitted"] is False


PROC = dict(no_freeze=a_no_freeze, tamper=a_tamper, order=a_order, repeat=a_repeat, freeze_once=a_freeze_once, exception=a_exception, readonly=a_readonly, newfile=a_newfile, removed=a_removed,
            fail=a_fail, pre_fail=a_pre_fail)


@pytest.mark.parametrize("name", sorted(PROC))
def test_honest_process(name, tmp_path, monkeypatch):
    PROC[name](Env(C0, tmp_path, monkeypatch))


def s_snapshot(M, tmp, mp):
    (tmp / "CARD.md").write_text("a", encoding="utf-8")
    (tmp / "GATES_X.md").write_text("g", encoding="utf-8")
    s0 = M.snapshot(tmp)
    (tmp / "GATES_X.md").write_text("g2", encoding="utf-8")
    (tmp / "ADMIT.json").write_text("r", encoding="utf-8")
    assert M.snapshot(tmp) == s0, "GATES* / ADMIT.json (авторы пишут EVIDENCE, координатор — результат) снимок не меняют"
    (tmp / "CARD.md").write_text("b", encoding="utf-8")
    assert M.snapshot(tmp) != s0, "снимок не видит изменение содержимого документа (по существованию, а не по sha)"
    (tmp / "CARD.md").write_text("a", encoding="utf-8")
    (tmp / "NEW.md").write_text("n", encoding="utf-8")
    assert M.snapshot(tmp) != s0, "снимок не видит новый файл"
    assert "выходы UE существуют" in s0 and any(k.endswith("CARD.md") for k in s0)


def _stub(M, mp, calls):
    put = lambda n, v: mp.setattr(M, n, v)      # noqa: E731
    put("snapshot", lambda outd=None, skip=(): {"a": "1"})
    put("admit", lambda cfg, out, lock, frz, pre=None: calls.append(("admit", cfg, out, lock, frz)) or 0)
    put("freeze", lambda path, out, lock: calls.append(("freeze", path, out, lock)) or {})
    put("lock_test", lambda: calls.append(("lock",)) or [])
    put("syn", lambda cfg, admit=False: calls.append(("syn", cfg, admit)) or ([], {}))
    mp.setattr(M.PR, "pre", lambda: calls.append(("pre",)) or {})


def s_main_dispatch(M, tmp, mp):
    calls = []
    _stub(M, mp, calls)
    assert M.main(["--admit"]) == 0 and calls == [("admit", M.CFG["admit"], M.ADMIT, M.LOCK, M.FREEZE)] and calls[0][1] is M.CFG["admit"]
    calls.clear()
    assert M.main(["--freeze"]) == 0 and calls == [("freeze", M.FREEZE, M.ADMIT, M.LOCK)]
    calls.clear()
    assert M.main(["--smoke"]) == 0 and calls == [("syn", M.CFG["smoke"], False)], calls
    calls.clear()
    assert M.main(["--lock-test"]) == 0 and calls == [("lock",)]
    calls.clear()
    assert M.main(["--pre"]) == 0 and calls == [("pre",)]
    calls.clear()
    assert M.main([]) == 2 and calls == [], "без режима ничего не запускается"


def s_main_ro(M, tmp, mp):
    """`--pre` только читает: проверка, пишущая или создающая файл в охраняемом каталоге, даёт rc 1 (снимок до и после, а не отсутствие файлов)."""
    real = M.snapshot
    mp.setattr(M, "snapshot", lambda outd=None, skip=(): real(tmp))
    (tmp / "CARD.md").write_text("a", encoding="utf-8")
    mp.setattr(M.PR, "pre", lambda: {})
    assert M.main(["--pre"]) == 0
    mp.setattr(M.PR, "pre", lambda: (tmp / "CARD.md").write_text("b", encoding="utf-8") and {})
    assert M.main(["--pre"]) == 1, "проверка изменила охраняемый файл, а --pre вернул 0"
    (tmp / "CARD.md").write_text("a", encoding="utf-8")
    mp.setattr(M.PR, "pre", lambda: (tmp / "NEW.md").write_text("n", encoding="utf-8") and {})
    assert M.main(["--pre"]) == 1, "проверка создала файл, а --pre вернул 0"


def s_main_seeds(M, tmp, mp):
    calls = []
    _stub(M, mp, calls)
    for mode, arg in (("smoke", "--smoke"), ("lock", "--lock-test")):
        cfg = dict(M.CFG)
        cfg[mode] = dict(null=(49400,), ue=(), rev=(), c=(), w0w=())
        mp.setattr(M, "CFG", cfg)
        H.expect_refuse(lambda: M.main([arg]), "режим %s с seed вне 49300…49399" % mode)
    assert calls == [], "расчёт запущен с seeds вне разработки"


def s_defaults(M, tmp, mp):
    battle = [M.ADMIT, M.LOCK, M.FREEZE, M.OUTD, M.OUTD / "REG.json"]
    for f in (M.freeze, M.admit, M.frozen_bad, M.lock_test):
        for p in inspect.signature(f).parameters.values():
            assert p.default is inspect.Parameter.empty or not any(p.default == b for b in battle), "%s: параметр %s связан с боевым путём при определении функции (№ 204 в)" % (f.__name__, p.name)
    assert M.SCR != M.OUTD and H.ROOT not in M.SCR.parents and M.OUTD not in M.SCR.parents, "lock-test пишет не в scratchpad"


SMOD = dict(snapshot=s_snapshot, main_dispatch=s_main_dispatch, main_ro=s_main_ro, main_seeds=s_main_seeds, defaults=s_defaults)


@pytest.mark.parametrize("name", sorted(SMOD))
def test_honest_state(name, tmp_path, monkeypatch):
    SMOD[name](C0, tmp_path, monkeypatch)


def test_closure_honest():
    c = C0.closure()
    assert "models_v2/s18/due_syn.py" in c and "models_v2/s18/due_rule.py" in c and "store_sha256" in c and any(k.endswith("rck.parquet") for k in c)
    assert c["models_v2/s18/due_syn.py"] == H.sha(H.S18 / "due_syn.py") and all(len(v) == 64 for v in c.values())


ADM = "    ro = snapshot(out.parent, (out.name, lock.name, frz.name)) == before\n"
MAIN = "    ro = snapshot() == before\n    ok = ro and not any(bad.values())"
RET = '    return ["%s: %s ≠ FREEZE" % (g, k) for g in ("files", "inputs", "closure") for k in sorted(set(fr.get(g, {})) | set(now[g])) if fr.get(g, {}).get(k) != now[g].get(k)]'
MUT = [
    ("admit_without_freeze_check", "no_freeze", PROC, [("    fb = frozen_bad(frz)\n    if fb:", "    fb = []\n    if fb:")]),
    ("frozen_bad_flat_files_closure", "tamper", PROC, [(RET, '    fa, na = {**fr["files"], **fr["inputs"], **fr["closure"]}, {**now["files"], **now["inputs"], **now["closure"]}\n    return ["%s ≠ FREEZE" % k for k in sorted(set(fa) | set(na)) if fa.get(k) != na.get(k)]')]),
    ("frozen_bad_inputs_ignored", "tamper", PROC, [('for g in ("files", "inputs", "closure") for k', 'for g in ("files", "closure") for k')]),
    ("frozen_bad_ignores_new_module", "tamper", PROC, [("sorted(set(fr.get(g, {})) | set(now[g]))", "sorted(set(fr.get(g, {})))")]),
    ("frozen_bad_ignores_vanished", "tamper", PROC, [("sorted(set(fr.get(g, {})) | set(now[g]))", "sorted(set(now[g]))")]),
    ("lock_after_calc", "order", PROC, [('    lock.write_text(json.dumps({"v": "due-lock-1"', '    (lambda *a, **k: None)(json.dumps({"v": "due-lock-1"'), ("    b, res = syn(cfg, admit=True)\n", '    b, res = syn(cfg, admit=True)\n    lock.write_text("x")\n')]),
    ("repeat_lock_only_allowed", "repeat", PROC, [("    if out.exists() or lock.exists():\n        raise SystemExit(\"%s или %s уже есть — допуск один", "    if out.exists():\n        raise SystemExit(\"%s или %s уже есть — допуск один")]),
    ("lock_removed_on_exception", "exception", PROC, [("    bad = (pre or PR.pre)()\n", "    try:\n        bad = (pre or PR.pre)()\n    except BaseException:\n        lock.unlink()\n        raise\n")]),
    ("freeze_overwrites", "freeze_once", PROC, [("    if path.exists() or out.exists() or lock.exists():", "    if False:")]),
    ("freeze_ignores_lock_and_result", "freeze_once", PROC, [("    if path.exists() or out.exists() or lock.exists():", "    if path.exists():")]),
    ("readonly_ignored_in_admit", "readonly", PROC, [(ADM + "    ok = ro and not any(bad.values())", ADM + "    ok = not any(bad.values())")]),
    ("readonly_only_old_keys", "newfile", PROC, [(ADM, "    ro = all(snapshot(out.parent, (out.name, lock.name, frz.name)).get(k) == v for k, v in before.items())\n")]),
    ("readonly_only_new_keys", "removed", PROC, [(ADM, "    ro = all(before.get(k) == v for k, v in snapshot(out.parent, (out.name, lock.name, frz.name)).items())\n")]),
    ("syn_failure_ignored", "fail", PROC, [('    bad["syn"] = b\n', '    bad["syn"] = []\n')]),
    ("pre_failure_ignored", "pre_fail", PROC, [("    ok = ro and not any(bad.values())\n    rec = ", "    ok = ro\n    rec = ")]),
    ("admit_without_flag", "order", PROC, [("    b, res = syn(cfg, admit=True)\n", "    b, res = syn(cfg)\n")]),
    ("sha_by_existence", "snapshot", SMOD, [("_sha, SHA_IN, FILES_FIX, _cfg_bad = PR._sha, PR.SHA_IN, PR.FILES_FIX, PR._cfg_bad", 'SHA_IN, FILES_FIX, _cfg_bad = PR.SHA_IN, PR.FILES_FIX, PR._cfg_bad\n_sha = lambda p: "есть" if Path(p).exists() else "нет"')]),
    ("snapshot_counts_gates", "snapshot", SMOD, [(' and not p.name.startswith("GATES")]', "]")]),
    ("snapshot_counts_admit", "snapshot", SMOD, [("skip=(ADMIT.name, LOCK.name, FREEZE.name)", "skip=()")]),
    ("main_readonly_ignored", "main_ro", SMOD, [(MAIN, MAIN.replace("ok = ro and not", "ok = not"))]),
    ("main_seed_guard_off", "main_seeds", SMOD, [("    if key in CFG and _cfg_bad(CFG[key], *DEV, key):", "    if False:")]),
    ("main_lock_key_unchecked", "main_seeds", SMOD, [('key = "lock" if mode == "lock-test" else mode', "key = mode")]),
    ("main_admit_with_smoke_cfg", "main_dispatch", SMOD, [('return admit(CFG["admit"], ADMIT, LOCK, FREEZE)', 'return admit(CFG["smoke"], ADMIT, LOCK, FREEZE)')]),
    ("main_smoke_with_admit_flag", "main_dispatch", SMOD, [('syn(CFG[mode])[0]', 'syn(CFG[mode], admit=True)[0]')]),
    ("freeze_default_battle_paths", "defaults", SMOD, [("def freeze(path: Path, out: Path, lock: Path) -> dict:", "def freeze(path: Path = FREEZE, out: Path = ADMIT, lock: Path = LOCK) -> dict:")]),
    ("admit_default_battle_paths", "defaults", SMOD, [("def admit(cfg: dict, out: Path, lock: Path, frz: Path, pre=None) -> int:", "def admit(cfg: dict, out: Path = ADMIT, lock: Path = LOCK, frz: Path = FREEZE, pre=None) -> int:")]),
    ("lock_test_in_battle_dir", "defaults", SMOD, [('SCR = Path("', 'SCR = OUTD; _unused = Path("')]),
]


@pytest.mark.parametrize("tag,check,table,pairs", MUT, ids=["%s[%s]" % (m[0], m[1]) for m in MUT])
def test_mutant_caught(tag, check, table, pairs, tmp_path, monkeypatch):
    M = H.mutant("due_syn_chk", pairs, tag=tag)
    if table is PROC:
        assert H.caught(lambda: PROC[check](Env(M, tmp_path))), "мутант %s не пойман проверкой %s" % (tag, check)
    else:
        assert H.caught(lambda: SMOD[check](M, tmp_path, monkeypatch)), "мутант %s не пойман проверкой %s" % (tag, check)


def l_locktest(M, tmp, mp=None):
    """`lock_test()` на заглушках (`_shas`, `snapshot`, `syn`), пути SCR / FREEZE / ADMIT / LOCK — в tmp: честный код → пустой список провалов; боевые пути не трогаются."""
    Env(M, tmp, mp)
    put = (lambda n, v: mp.setattr(M, n, v)) if mp else (lambda n, v: setattr(M, n, v))
    put("SCR", tmp / "scr")
    for n, f in (("FREEZE", "FREEZE.json"), ("ADMIT", "ADMIT.json"), ("LOCK", "ADMIT.lock")):
        put(n, tmp / "live" / f)
    r = M.lock_test()
    assert r == [], r
    assert (tmp / "scr" / "lock").is_dir() and not (tmp / "live").exists()


def test_lock_test_honest_on_stubs(tmp_path, monkeypatch):
    l_locktest(C0, tmp_path, monkeypatch)


LT = ["admit_without_freeze_check", "lock_after_calc", "repeat_lock_only_allowed", "lock_removed_on_exception", "freeze_overwrites"]


@pytest.mark.parametrize("tag", LT)
def test_lock_test_detects_admit_mutant(tag, tmp_path):
    """`--lock-test` как инструмент: мутант `admit` / `freeze` обязан дать провал в самом `lock_test` (не только в тестах процесса)."""
    pairs = next(m[3] for m in MUT if m[0] == tag)
    assert H.caught(lambda: l_locktest(H.mutant("due_syn_chk", pairs, tag="lt_" + tag), tmp_path)), "lock_test не поймал %s" % tag


# ---- сторож seeds допуска (due_syn.guard / world / evaluate / syn) и наборы CFG ----
def g_guard(M, mp):
    for s in (49600, 49601, 49650, 49694, 49699):
        H.expect_refuse(lambda: M.guard(s), "guard(%d)" % s)
        H.expect_refuse(lambda: M.guard(s, False), "guard(%d, False)" % s)
        M.guard(s, True)
    for s in (49300, 49400, 49499, 49500, 49599, 49700, 49799):
        M.guard(s)
    assert M.SEEDS_ADMIT == (49600, 49699)
    for f in (M.guard, M.world, M.evaluate, M.syn):
        assert inspect.signature(f).parameters["admit"].default is False, f.__name__
    H.trap(mp, M)
    for kind in ("null", "ue", "rev", "c", "w0w"):
        for s in (49600, 49650, 49699):
            H.expect_refuse(lambda: M.world(D, kind, s), "world(%s, %d) без admit" % (kind, s))
        H.expect_refuse(lambda: M.evaluate(D, kind, 49650), "evaluate(%s, 49650) без admit" % kind)
        H.expect_refuse(lambda: M.syn(D, {kind: (49600, 49400)}), "syn(%s) с seed допуска" % kind)
    H.expect_refuse(lambda: M.world(D, "нет такого мира", 49400), "неизвестный мир")


def s_cfg(PR):
    lo, hi = PR.DEV
    assert (PR.DEV, PR.ADM) == ((49300, 49399), (49600, 49699))
    assert PR._cfg_bad(dict(a=(49300, 49399)), lo, hi, "x") == []
    for s in (49400, 49299, 49600, 49399 + 100):
        assert PR._cfg_bad(dict(a=(s,)), lo, hi, "x"), s
    adm, kinds = [s for v in PR.CFG["admit"].values() for s in v], ("null", "ue", "rev", "c", "w0w")
    assert [len(PR.CFG["admit"][k]) for k in kinds] == [50, 20, 10, 10, 5] and min(adm) == 49600 and max(adm) == 49694 and len(set(adm)) == 95
    assert PR.CFG["admit"]["null"][:5] == tuple(range(49600, 49605)) and PR.CFG["admit"]["ue"][0] == 49650
    dev = [s for nm in ("smoke", "lock") for v in PR.CFG[nm].values() for s in v] + list(PR.PRE.values())
    assert [len(PR.CFG["smoke"][k]) for k in kinds] == [50, 20, 5, 5, 5]
    assert all(lo <= s <= hi for s in dev) and len(set(dev)) == len(dev) and not set(dev) & set(adm)
    assert not any(49400 <= s <= 49599 for s in dev + adm), "seeds вне назначенных диапазонов или в диапазоне тестов / проверяющего"
    assert PR._cfg_bad(PR.CFG["admit"], *PR.ADM, "admit") == [] and PR._cfg_bad({"pre": tuple(PR.PRE.values())}, lo, hi, "pre") == []


def test_guard_honest(monkeypatch):
    g_guard(SY, monkeypatch)


def test_cfg_honest():
    s_cfg(PR0)


GMUT = [
    ("guard_range_shifted", [("SEEDS_ADMIT = (49600, 49699)", "SEEDS_ADMIT = (49700, 49799)")]),
    ("guard_hi_wider", [("SEEDS_ADMIT = (49600, 49699)", "SEEDS_ADMIT = (49600, 49799)")]),
    ("guard_lo_wider", [("SEEDS_ADMIT = (49600, 49699)", "SEEDS_ADMIT = (49500, 49699)")]),
    ("guard_lo_exclusive", [("SEEDS_ADMIT[0] <= int(seed)", "SEEDS_ADMIT[0] < int(seed)")]),
    ("guard_hi_exclusive", [("int(seed) <= SEEDS_ADMIT[1]", "int(seed) < SEEDS_ADMIT[1]")]),
    ("guard_never_refuses", [("<= SEEDS_ADMIT[1] and not admit", "<= SEEDS_ADMIT[1] and False")]),
    ("world_guard_bypassed", [('    guard(seed, admit)\n    if kind == "w0w":', '    guard(seed, True)\n    if kind == "w0w":')]),
    ("world_w0w_before_guard", [('    guard(seed, admit)\n    if kind == "w0w":\n        return KS.null(D, seed), D["F0"].copy(), None\n', '    if kind == "w0w":\n        return KS.null(D, seed), D["F0"].copy(), None\n    guard(seed, admit)\n')]),
    ("evaluate_admit_default_true", [("def evaluate(D: dict, kind: str, seed: int, admit: bool = False", "def evaluate(D: dict, kind: str, seed: int, admit: bool = True")]),
    ("world_admit_default_true", [("def world(D: dict, kind: str, seed: int, admit: bool = False)", "def world(D: dict, kind: str, seed: int, admit: bool = True)")]),
]


@pytest.mark.parametrize("tag,pairs", GMUT, ids=[m[0] for m in GMUT])
def test_guard_mutant_caught(tag, pairs, monkeypatch):
    M = H.mutant("due_syn", pairs, tag="g_" + tag)
    assert H.caught(lambda: g_guard(M, monkeypatch)), "сторож seeds: мутант %s не пойман" % tag


CMUT = [
    ("cfg_bad_open_above", [("for s in v if not lo <= s <= hi]", "for s in v if not lo <= s]")]),
    ("cfg_bad_open_below", [("for s in v if not lo <= s <= hi]", "for s in v if not s <= hi]")]),
    ("dev_range_widened", [("DEV, ADM = (49300, 49399), (49600, 49699)", "DEV, ADM = (49300, 49499), (49600, 49699)")]),
    ("admit_ue_beyond_49694", [("ue=tuple(range(49650, 49670))", "ue=tuple(range(49650, 49700))")]),
    ("smoke_into_test_range", [("null=tuple(range(49310, 49360))", "null=tuple(range(49310, 49460))")]),
    ("pre_seed_in_admit", [("w0w=49305)", "w0w=49690)")]),
    ("lock_seed_in_test_range", [("lock\": dict(null=(49395,)", "lock\": dict(null=(49450,)")]),
]


@pytest.mark.parametrize("tag,pairs", CMUT, ids=[m[0] for m in CMUT])
def test_cfg_mutant_caught(tag, pairs):
    assert H.caught(lambda: s_cfg(H.mutant("due_syn_pre", pairs, tag="c_" + tag))), "CFG: мутант %s не пойман" % tag
