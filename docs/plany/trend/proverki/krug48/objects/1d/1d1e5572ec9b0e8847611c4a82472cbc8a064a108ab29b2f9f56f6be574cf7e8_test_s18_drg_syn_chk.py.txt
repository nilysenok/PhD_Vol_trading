"""RG, T2 (не автор): `drg_syn_chk` — заморозка, замок до расчёта, единственность допуска, сверка каждого sha до замка (в т. ч. общий ключ файлов и замыкания, № 192), «только чтение» снимком (№ 123, 204 г),
seeds (сторож, диапазоны CFG), допуск зовёт `syn(..., admit=True)`. `_shas`, `snapshot`, `syn` подменены управляемыми заглушками; пути FREEZE / ADMIT / LOCK — tmp_path (боевые не создаются).
Мутанты — копии `drg_syn_chk` / `drg_syn` в scratchpad rgt2/. Seeds допуска 42400…42499 в расчёты не передаются (константы только читаются)."""
from __future__ import annotations

import json

import numpy as np
import pytest

import s18_drg_syn_helpers as H
from models_v2.s18 import drg_syn as SYN
from models_v2.s18 import drg_syn_chk as C0

guard = H.guard
SHARED = "models_v2/s18/drg_syn.py"
SNAP0 = C0.snapshot


class Env:
    def __init__(self, M, tmp, mp=None):
        self.M, self.tmp, self.calls, self.syn_args = M, tmp, [], []
        self.files = {f: "f" * 64 for f in C0.FILES_FIX}
        self.inp = {f: "i" * 64 for f in C0.SHA_IN}
        self.clos = {SHARED: self.files[SHARED], "models_v2/s18/wf_data.py": "c" * 64, "store_sha256": "s" * 64}
        self.snap = {"реестр": "1", "rck": "2"}
        put = (lambda n, v: mp.setattr(M, n, v)) if mp else (lambda n, v: setattr(M, n, v))
        put("_shas", lambda: {"files": dict(self.files), "inputs": dict(self.inp), "closure": dict(self.clos)})
        put("snapshot", lambda outd=None, skip=(): dict(self.snap))
        put("syn", lambda cfg, admit=False: self.syn_args.append((cfg, admit)) or ([], {"null_RGe": {}, "hi": {}}))
        self.out, self.lock, self.frz = tmp / "ADMIT.json", tmp / "ADMIT.lock", tmp / "FREEZE.json"
        self.cfg = {"null": (42190, 42192), "hi": (42193,), "all": (), "lat": ()}

    def pre(self, ret=None, side=None):
        def f():
            self.calls.append(self.lock.exists())
            if side:
                side()
            return {} if ret is None else ret
        return f

    def admit(self, pre=None, cfg=None):
        return self.M.admit(cfg or self.cfg, self.out, self.lock, self.frz, pre=pre or self.pre())

    def reset(self):
        self.files = {f: "f" * 64 for f in C0.FILES_FIX}
        self.inp = {f: "i" * 64 for f in C0.SHA_IN}
        self.clos = {SHARED: self.files[SHARED], "models_v2/s18/wf_data.py": "c" * 64, "store_sha256": "s" * 64}


def a_no_freeze(e):
    H.expect_refuse(lambda: e.admit(), "допуск без FREEZE")
    assert not e.lock.exists() and not e.out.exists() and e.calls == [] and e.syn_args == []


def a_tamper(e):
    e.M.freeze(e.frz, e.out, e.lock)
    tam = {"файл": lambda: e.files.__setitem__(C0.FILES_FIX[0], "x" * 64), "вход": lambda: e.inp.__setitem__(next(iter(e.inp)), "x" * 64),
           "замыкание": lambda: e.clos.__setitem__("models_v2/s18/wf_data.py", "x" * 64), "склад": lambda: e.clos.__setitem__("store_sha256", "x" * 64),
           "общий ключ (только файлы)": lambda: e.files.__setitem__(SHARED, "x" * 64), "общий ключ (только замыкание)": lambda: e.clos.__setitem__(SHARED, "x" * 64)}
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
    assert lk["v"] == "drg-lock-1" and lk["seeds"]["null"] == [42190, 42192] and set(lk["sha256"]) == {"files", "inputs", "closure"}
    assert r["v"] == "drg-admit-1" and r["admitted"] is True and r["read_only"] is True and r["fail"] == {}
    assert e.syn_args == [(e.cfg, True)], "допуск не передал admit=True и cfg в syn: %s" % e.syn_args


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


def a_fail(e):
    e.M.freeze(e.frz, e.out, e.lock)
    e.M.syn = lambda cfg, admit=False: (["A-NZ RG-e: подложено"], {"hi": {}})
    rc = e.admit()
    r = json.loads(e.out.read_text(encoding="utf-8"))
    assert rc == 1 and r["admitted"] is False and "syn" in r["fail"], "провал условия допуска не закрывает допуск"
    assert e.lock.exists()


def a_pre_fail(e):
    e.M.freeze(e.frz, e.out, e.lock)
    assert e.admit(pre=e.pre(ret={"inputs": ["sha ≠"]})) == 1 and json.loads(e.out.read_text(encoding="utf-8"))["admitted"] is False


def a_admit_flag(e):
    e.M.freeze(e.frz, e.out, e.lock)
    e.admit(cfg=e.M.CFG["admit"])
    assert e.syn_args and e.syn_args[0][1] is True and e.syn_args[0][0] is e.M.CFG["admit"]


PROC = dict(no_freeze=a_no_freeze, tamper=a_tamper, order=a_order, repeat=a_repeat, freeze_once=a_freeze_once, exception=a_exception, readonly=a_readonly, fail=a_fail, pre_fail=a_pre_fail,
            admit_flag=a_admit_flag)


@pytest.mark.parametrize("name", sorted(PROC))
def test_honest_process(name, tmp_path, monkeypatch):
    PROC[name](Env(C0, tmp_path, monkeypatch))


def s_snapshot(M, tmp, mp=None):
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
    assert "выходы RG существуют" in s0


def s_main_ro(M, tmp, mp=None):
    """`--pre` только читает: проверка, пишущая файл в охраняемый каталог, даёт rc 1 (проверка снимком до и после, а не отсутствием файлов)."""
    put = (lambda n, v: mp.setattr(M, n, v)) if mp else (lambda n, v: setattr(M, n, v))
    real = M.snapshot
    put("snapshot", lambda outd=None, skip=(): real(tmp))
    (tmp / "CARD.md").write_text("a", encoding="utf-8")
    put("CHECKS", {"w": lambda: []})
    assert M.main(["--pre"]) == 0
    put("CHECKS", {"w": lambda: (tmp / "CARD.md").write_text("b", encoding="utf-8") and []})
    assert M.main(["--pre"]) == 1, "проверка изменила охраняемый файл, а --pre вернул 0"
    (tmp / "CARD.md").write_text("a", encoding="utf-8")
    put("CHECKS", {"w": lambda: (tmp / "NEW.md").write_text("n", encoding="utf-8") and []})
    assert M.main(["--pre"]) == 1, "проверка создала файл, а --pre вернул 0"


def s_main_seeds(M, tmp, mp=None):
    put = (lambda n, v: mp.setattr(M, n, v)) if mp else (lambda n, v: setattr(M, n, v))
    calls = []
    put("syn", lambda cfg, admit=False: calls.append(cfg) or ([], {}))
    for mode in ("smoke", "lock"):
        cfg = dict(M.CFG)
        cfg[mode] = dict(null=(42400,), hi=(), all=(), lat=())
        put("CFG", cfg)
        H.expect_refuse(lambda: M.main(["--" + ("smoke" if mode == "smoke" else "lock-test")]), "режим %s с seed допуска" % mode)
    assert calls == [], "расчёт запущен с seeds допуска"


def s_cfg(M, tmp, mp=None):
    lo, hi = C0.DEV
    assert M._cfg_bad(dict(a=(42100, 42199)), lo, hi, "x") == []
    for s in (42400, 42200, 42099, 42200 + 100):
        assert M._cfg_bad(dict(a=(s,)), lo, hi, "x"), s
    allx = [s for k in ("admit", "smoke", "lock") for v in C0.CFG[k].values() for s in v]
    adm = [s for v in C0.CFG["admit"].values() for s in v]
    assert min(adm) == 42400 and max(adm) <= 42489 and len(adm) == 90 and len(set(adm)) == 90
    assert not any(42200 <= s <= 42399 or 42490 <= s <= 42599 for s in allx), "seeds вне назначенных диапазонов или в диапазоне тестов / проверяющего"
    assert all(lo <= s <= hi for k in ("smoke", "lock") for v in C0.CFG[k].values() for s in v) and not set(adm) & {s for k in ("smoke", "lock") for v in C0.CFG[k].values() for s in v}
    assert C0.CFG["admit"]["null"][:5] == tuple(range(42400, 42405)) and len(C0.CFG["admit"]["hi"]) == 20


def _seeds_check(M, tmp, mp=None):
    return M.k_seeds()


SMOD = dict(snapshot=s_snapshot, main_ro=s_main_ro, main_seeds=s_main_seeds, cfg=s_cfg)


@pytest.mark.parametrize("name", sorted(SMOD))
def test_honest_state(name, tmp_path, monkeypatch):
    SMOD[name](C0, tmp_path, monkeypatch)


def test_k_seeds_honest(monkeypatch):
    monkeypatch.setitem(C0._C, "D", H.frame())
    assert C0.k_seeds() == []


def test_pre_real_reads_only(monkeypatch):
    """Реальный `--pre`: снимок и список файлов RG до и после равны, боевые FREEZE/ADMIT.* и выходы RG не появились."""
    monkeypatch.setitem(C0._C, "D", H.frame())
    before, files = C0.snapshot(), sorted(p.name for p in H.RG.glob("*"))
    rc = C0.main(["--pre"])
    assert rc in (0, 1) and C0.snapshot() == before and sorted(p.name for p in H.RG.glob("*")) == files
    assert not (H.RG / "FREEZE.json").exists() and not (H.RG / "ADMIT.json").exists() and not (H.RG / "ADMIT.lock").exists() and not (H.ROOT / "data/regen/harj_struct/DRE/RG").exists()


ADM = "    ro = snapshot(out.parent, (out.name, lock.name, frz.name)) == before\n    ok = ro and not any(bad.values())"
MAIN = "    ro = snapshot() == before\n    ok = ro and not any(bad.values())"
MUT = [
    ("admit_without_freeze_check", "no_freeze", PROC, [("    fb = frozen_bad(frz)\n    if fb:", "    fb = []\n    if fb:")]),
    ("frozen_bad_flat_files_closure", "tamper", PROC, [('    return ["%s: %s ≠ FREEZE" % (g, k) for g in ("files", "inputs", "closure") for k in sorted(set(fr.get(g, {})) | set(now[g])) if fr.get(g, {}).get(k) != now[g].get(k)]',
                                                        '    fa, na = {**fr["files"], **fr["inputs"], **fr["closure"]}, {**now["files"], **now["inputs"], **now["closure"]}\n    return ["%s ≠ FREEZE" % k for k in sorted(set(fa) | set(na)) if fa.get(k) != na.get(k)]')]),
    ("frozen_bad_inputs_ignored", "tamper", PROC, [('for g in ("files", "inputs", "closure") for k', 'for g in ("files", "closure") for k')]),
    ("lock_after_calc", "order", PROC, [('    lock.write_text(json.dumps({"v": "drg-lock-1"', '    (lambda *a, **k: None)(json.dumps({"v": "drg-lock-1"'), ("    b, res = syn(cfg, admit=True)\n", '    b, res = syn(cfg, admit=True)\n    lock.write_text("x")\n')]),
    ("repeat_lock_only_allowed", "repeat", PROC, [("    if out.exists() or lock.exists():\n        raise SystemExit(\"%s или %s уже есть — допуск один", "    if out.exists():\n        raise SystemExit(\"%s или %s уже есть — допуск один")]),
    ("lock_removed_on_exception", "exception", PROC, [("    bad = (pre or _pre)()\n", "    try:\n        bad = (pre or _pre)()\n    except BaseException:\n        lock.unlink()\n        raise\n")]),
    ("freeze_overwrites", "freeze_once", PROC, [("    if path.exists() or out.exists() or lock.exists():", "    if False:")]),
    ("freeze_ignores_lock_and_result", "freeze_once", PROC, [("    if path.exists() or out.exists() or lock.exists():", "    if path.exists():")]),
    ("readonly_ignored_in_admit", "readonly", PROC, [(ADM, ADM.replace("ok = ro and not", "ok = not"))]),
    ("syn_failure_ignored", "fail", PROC, [('    bad["syn"] = b\n', '    bad["syn"] = []\n')]),
    ("pre_failure_ignored", "pre_fail", PROC, [("    ok = ro and not any(bad.values())\n    rec = ", "    ok = ro\n    rec = ")]),
    ("admit_without_flag", "admit_flag", PROC, [("    b, res = syn(cfg, admit=True)\n", "    b, res = syn(cfg)\n")]),
    ("sha_by_existence", "snapshot", SMOD, [('return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"', 'return "есть" if p.exists() else "нет"')]),
    ("main_readonly_ignored", "main_ro", SMOD, [(MAIN, MAIN.replace("ok = ro and not", "ok = not"))]),
    ("main_seed_guard_off", "main_seeds", SMOD, [("    if key in CFG and _cfg_bad(CFG[key], *DEV, key):", "    if False:")]),
    ("cfg_bad_open_above", "cfg", SMOD, [("for s in v if not lo <= s <= hi]", "for s in v if not lo <= s]")]),
]


@pytest.mark.parametrize("tag,check,table,pairs", MUT, ids=["%s[%s]" % (m[0], m[1]) for m in MUT])
def test_mutant_caught(tag, check, table, pairs, tmp_path):
    M = H.mutant("drg_syn_chk", pairs, tag=tag)
    if table is PROC:
        assert H.caught(lambda: PROC[check](Env(M, tmp_path))), "мутант %s не пойман проверкой %s" % (tag, check)
    else:
        assert H.caught(lambda: SMOD[check](M, tmp_path)), "мутант %s не пойман проверкой %s" % (tag, check)


SEED_MUT = [
    ("guard_range_shifted", [("SEEDS_ADMIT = (42400, 42499)", "SEEDS_ADMIT = (42500, 42599)")]),
    ("world_hi_guard_bypassed", [("guard(seed, admit)\n    return gen_hi", "guard(seed, True)\n    return gen_hi")]),
    ("world_lat_guard_bypassed", [("guard(seed, admit)\n    return gen_lat", "guard(seed, True)\n    return gen_lat")]),
    ("world_all_no_guard", [("guard(seed, admit)\n    return DW.eff", "return DW.eff")]),
]


@pytest.mark.parametrize("tag,pairs", SEED_MUT, ids=[m[0] for m in SEED_MUT])
def test_k_seeds_catches_guard_mutants(tag, pairs, monkeypatch):
    """Допуск seeds 42400… без флага (мутант сторожа в `drg_syn`) ловится проверкой `--pre seeds`."""
    monkeypatch.setitem(C0._C, "D", H.frame())
    monkeypatch.setattr(C0, "SYN", H.mutant("drg_syn", pairs, tag="ks_" + tag))
    assert C0.k_seeds(), "k_seeds не поймал мутант сторожа %s" % tag
