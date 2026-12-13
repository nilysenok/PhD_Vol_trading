"""W13-GT, тестировщик: `wgt_chk` — допуск, фиксация, настройка, только чтение (гейты P12, P13, A1, T1). Все допуски — на копиях в tmp_path (`H.patch_paths`): боевые `GT/FREEZE.json`, `ADMIT.*` не создаются;
расчёт `syn` подменён заглушкой, `S.repeat` — заглушкой с конструкцией мер (проверочные и настроечные seeds 93600–93999 не вычисляются: любой настоящий вызов вне 93400–93499 — отказ автоиспользуемого сторожа).
Известные дефекты — `xfail(strict=True)` с воспроизведением."""
import json

import numpy as np
import pytest

import s18_wgt_helpers as H

CH, S, P = H.CH, H.S, H.P


@pytest.fixture(autouse=True)
def _guard(monkeypatch):
    real = S.repeat

    def guarded(i, k, w, seed, run_gt=True):
        assert 93400 <= seed <= 93499, "сторож: seed %d вне тестового диапазона 93400–93499" % seed
        return real(i, k, w, seed, run_gt)
    monkeypatch.setattr(S, "repeat", guarded)
    monkeypatch.setattr(CH, "syn", lambda cfg, k: (_ for _ in ()).throw(AssertionError("настоящий syn вызван")))
    yield
    assert H.K.ALLOW_REAL_G[0] is False and not H.real_artifacts(), "боевые замок/допуск/эталон не должны появляться: %s" % H.real_artifacts()


class Env:
    def __init__(self, tmp, mp):
        self.tmp, self.mp = tmp, mp
        self.f = tmp / "f1.txt"
        self.f.write_text("A", encoding="utf-8")
        H.patch_paths(mp, tmp, [str(self.f)])
        mp.setattr(CH.P, "closure", lambda: {"mod.py": "c1"})
        self.tune(True)

    def tune(self, valid=True, k=2):
        CH.TUNE.write_text(json.dumps({"v": "gt-tune-1", "valid": valid, "k": k}), encoding="utf-8")

    def freeze(self):
        assert CH.freeze() == 0

    def admit(self, cfg=None, pre=None, syn=None):
        self.calls = []
        self.mp.setattr(CH, "syn", syn or (lambda c, k: (self.calls.append(("syn", k)) or [], {})))
        return CH.admit(cfg or CH.CFG["admit"], CH.ADMIT, CH.LOCK, pre=pre or (lambda: self.calls.append("pre") or {}))

    def refused(self, what, **kw):
        state = (CH.LOCK.exists(), CH.ADMIT.exists())
        with pytest.raises(SystemExit):
            self.admit(**kw)
        assert self.calls == [] and (CH.LOCK.exists(), CH.ADMIT.exists()) == state, "расчёт, замок или результат при отказе: %s" % what


@pytest.fixture
def env(tmp_path, monkeypatch):
    return Env(tmp_path, monkeypatch)


def test_seeds_are_exactly_the_declared_sets_and_checked_before_lock(env):
    a = CH.CFG["admit"]
    exp = dict(a=(93700, 93800), b=(93800, 93850), c=(93850, 93950), g_cal=(93950, 93960), g_stress=(93960, 93970), g_inj=(93970, 93980))
    assert {k: (v[0], v[-1] + 1) for k, v in a.items()} == exp and all(list(v) == list(range(x, y)) for (x, y), v in zip(exp.values(), a.values()))
    txt = (H.ROOT / "docs/otchety/harj_struct/GT/SEEDS.md").read_text(encoding="utf-8")
    for x, y in exp.values():
        assert "%d–%d" % (x, y - 1) in txt
    assert CH._seeds_ok(a)
    env.freeze()
    bad = [dict(a, a=tuple(range(93701, 93801))), dict(a, a=a["a"][:-1]), dict(a, g_inj=a["g_inj"] + (93980,)), dict(a, a=tuple(range(93600, 93700))), dict(a, b=a["c"], c=a["b"] + a["c"][50:]),
           dict(a, a=a["a"][:-1] + (93700,)), dict(a, c=tuple(reversed(a["c"]))), {k: v for k, v in a.items() if k != "g_cal"}]
    for i, cfg in enumerate(bad):
        assert not CH._seeds_ok(cfg), i
        env.refused("seeds %d" % i, cfg=cfg)


def test_refusals_before_lock_no_freeze_sha_closure_tune_existing_files(env):
    env.refused("нет FREEZE.json")
    env.freeze()
    env.f.write_text("B", encoding="utf-8")
    env.refused("sha файла фиксации изменён")
    env.f.write_text("A", encoding="utf-8")
    env.mp.setattr(CH.P, "closure", lambda: {"mod.py": "c2"})
    env.refused("sha замыкания изменён")
    env.mp.setattr(CH.P, "closure", lambda: {"mod.py": "c1", "new.py": "c3"})
    env.refused("файл замыкания вне эталона")
    env.mp.setattr(CH.P, "closure", lambda: {})
    env.refused("файл замыкания исчез")
    env.mp.setattr(CH.P, "closure", lambda: {"mod.py": "c1"})
    env.tune(False)
    env.refused("мир негоден")
    env.tune(True)
    CH.ADMIT.write_text("{}", encoding="utf-8")
    env.refused("ADMIT.json существует")
    CH.ADMIT.unlink()
    CH.LOCK.write_text('{"v": "old"}', encoding="utf-8")
    env.refused("замок существует")
    assert CH.LOCK.read_text(encoding="utf-8") == '{"v": "old"}'
    CH.LOCK.unlink()
    assert env.admit() == 0 and env.calls == ["pre", ("syn", 2)], "честный путь проходит после снятия причин (k — из TUNE.json)"


def test_freeze_compares_files_and_closure_separately_collision_not_hidden(env):
    """№ 192: ключ в `files` и в `closure` одновременно; изменение только `files` не прячется слиянием словарей."""
    env.mp.setattr(CH.P, "closure", lambda: {str(env.f): "same"})
    env.freeze()
    assert CH.freeze_diff() == []
    env.f.write_text("CHANGED", encoding="utf-8")
    d = CH.freeze_diff()
    assert d and any(x.startswith("files:") for x in d), d
    env.refused("слияние словарей скрыло бы расхождение")
    env.f.write_text("A", encoding="utf-8")
    env.mp.setattr(CH.P, "closure", lambda: {str(env.f): "other"})
    d = CH.freeze_diff()
    assert d and any(x.startswith("closure:") for x in d), d


def test_freeze_is_written_once_and_requires_valid_tune_and_existing_files(env):
    fr = CH.FREEZE
    env.tune(False)
    with pytest.raises(SystemExit):
        CH.freeze()
    assert not fr.exists()
    env.tune(True)
    env.f.unlink()
    with pytest.raises(SystemExit):
        CH.freeze()
    assert not fr.exists()
    env.f.write_text("A", encoding="utf-8")
    assert CH.freeze() == 0
    rec = json.loads(fr.read_text(encoding="utf-8"))
    assert rec["v"] == "wgt-freeze-1" and set(rec["sha256"]) == {"files", "closure"} and list(rec["sha256"]["files"]) == [str(env.f)] and rec["sha256"]["closure"] == {"mod.py": "c1"}
    before = fr.read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        CH.freeze()
    assert fr.read_text(encoding="utf-8") == before
    fr.unlink()
    CH.ADMIT.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        CH.freeze()
    CH.ADMIT.unlink()
    CH.LOCK.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        CH.freeze()
    assert not fr.exists()


def test_check_freeze_and_check_modes_only_read(env, capsys):
    assert CH.main(["--check-freeze"]) == 1 and CH.main(["--check"]) == 1, "нет эталона — расхождение"
    env.freeze()
    snap = {p.name: p.read_bytes() for p in env.tmp.iterdir()}
    assert CH.main(["--check-freeze"]) == 0 and CH.main(["--check"]) == 0
    assert {p.name: p.read_bytes() for p in env.tmp.iterdir()} == snap
    env.f.write_text("Z", encoding="utf-8")
    assert CH.main(["--check-freeze"]) == 1 and CH.main(["--check"]) == 1
    assert {p.name: p.read_bytes() for p in env.tmp.iterdir() if p.name != "f1.txt"} == {k: v for k, v in snap.items() if k != "f1.txt"}


def test_lock_precedes_first_calculation_and_is_not_removed_by_exception(env):
    env.freeze()
    order = []
    pre = lambda: order.append(CH.LOCK.exists()) or {}
    assert env.admit(pre=pre) == 0 and order == [True]
    lk, rec = json.loads(CH.LOCK.read_text(encoding="utf-8")), json.loads(CH.ADMIT.read_text(encoding="utf-8"))
    assert lk["v"] == "wgt-lock-1" and lk["k"] == 2 and set(lk["sha256"]) == {"files", "closure"} and rec["admitted"] is True and rec["read_only"] is True and rec["seeds"] == lk["seeds"]
    assert CH.LOCK.stat().st_mtime <= CH.ADMIT.stat().st_mtime
    before = CH.ADMIT.read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        env.admit()
    assert env.calls == [] and CH.ADMIT.read_text(encoding="utf-8") == before
    CH.ADMIT.unlink()
    with pytest.raises(SystemExit):
        env.admit()
    assert env.calls == [] and not CH.ADMIT.exists(), "повтор при существующем замке"


@pytest.mark.parametrize("where", ["pre", "syn"])
def test_exception_in_the_middle_keeps_lock_and_blocks_repeat(env, where):
    env.freeze()

    def boom(*a):
        raise RuntimeError("подложено")
    kw = dict(pre=boom) if where == "pre" else dict(syn=boom)
    with pytest.raises(RuntimeError):
        env.admit(**kw)
    assert CH.LOCK.exists() and not CH.ADMIT.exists()
    with pytest.raises(SystemExit):
        env.admit()
    assert env.calls == []


def test_failed_condition_or_failed_pre_is_recorded_and_not_admitted(env):
    env.freeze()
    assert env.admit(syn=lambda c, k: (["A-NZ: подложено"], {})) == 1
    rec = json.loads(CH.ADMIT.read_text(encoding="utf-8"))
    assert rec["admitted"] is False and rec["fail"]["syn"] and rec["read_only"] is True
    CH.ADMIT.unlink()
    CH.LOCK.unlink()
    assert env.admit(pre=lambda: {"nest": ["подложено"]}) == 1 and json.loads(CH.ADMIT.read_text(encoding="utf-8"))["fail"]["nest"] == ["подложено"]


def test_admit_notices_changed_existing_protected_file_and_read_only_false(env):
    env.freeze()

    def touch(c, k):
        CH.TUNE.write_text(json.dumps({"valid": True, "k": 9}), encoding="utf-8")
        return [], {}
    assert env.admit(syn=touch) == 1
    rec = json.loads(CH.ADMIT.read_text(encoding="utf-8"))
    assert rec["read_only"] is False and rec["admitted"] is False and any("TUNE.json" in f for f in rec["changed_files"])


def test_admit_notices_new_file_created_in_gt_directory(env):
    env.freeze()

    def create(c, k):
        (env.tmp / "NEW_OUTPUT.csv").write_text("x", encoding="utf-8")
        return [], {}
    assert env.admit(syn=create) == 1


def test_not_connected_wave_refuses_without_lock(env):
    env.freeze()
    env.mp.setattr(CH, "connected", lambda: False)
    with pytest.raises(SystemExit):
        CH.admit(CH.CFG["admit"], CH.ADMIT, CH.LOCK)
    assert not CH.LOCK.exists() and not CH.ADMIT.exists()
    assert isinstance(CH.connected(), bool)


def test_check_admit_reads_only_and_maps_ok(env):
    assert CH.main(["--check-admit", "A-NZ"]) == 1
    CH.ADMIT.write_text(json.dumps({"result": {"A-NZ": {"ok": True}, "A-CH": {"ok": False}}}), encoding="utf-8")
    snap = CH.ADMIT.read_bytes()
    assert CH.main(["--check-admit", "A-NZ"]) == 0 and CH.main(["--check-admit", "A-CH"]) == 1 and CH.main(["--check-admit", "A-F"]) == 1
    assert CH.ADMIT.read_bytes() == snap
    CH.ADMIT.unlink()


# ---- пороги допуска (known-answer по конструкции мер, `S.repeat` подменён) ----
def fake_repeat(share_a=0.5, share_c=0.5, pure=0.9, finite=lambda w, s: True, c=lambda s: 0.1, gt_pure_equal=False):
    def rep(i, k, w, seed, run_gt=True):
        sh = share_c if w == "c" else share_a
        gt = pure if gt_pure_equal and w == "a" else (1.0 - sh if not isinstance(sh, str) else 0.0)
        e = dict(half=1.0, ctrl=0.5, p00=pure, p01=pure, p10=pure, p11=pure, gt=gt)
        e["or"] = 0.0
        if w == "a" and share_a == "den<0":
            e.update({"or": 3.0, "gt": 2.5})
        r = dict(seed=seed, world=w, k=k, finite=finite(w, seed), pi_lo=0.01, pi_hi=0.99, big=0.0, n_diff=1, dpi=0.1, dpi_ctrl=0.2, e=e, q=dict(e), q_or=1.0, c=c(seed))
        if w == "c":
            r["eh"] = {n: (v, v) for n, v in e.items()}
        return r
    return rep


@pytest.fixture
def syn():
    return real_syn()


def test_thresholds_share_040_pure_and_b8_boundaries(monkeypatch, syn):
    cfg = CH.CFG["admit"]
    monkeypatch.setattr(P, "inp", lambda: {})

    def go(**kw):
        monkeypatch.setattr(S, "repeat", fake_repeat(**kw))
        return syn(cfg, 2)
    bad, res = go()
    assert bad == [] and all(res[k]["ok"] for k in ("A-NZ", "A-CH", "A-PURE", "A-B8", "A-F")) and res["A-B8"]["n_all"] == 50 and res["A-F"]["runs"] == 280
    bad, res = go(share_a=0.39)
    assert any(b.startswith("A-NZ") for b in bad) and not res["A-NZ"]["ok"] and res["A-CH"]["ok"]
    bad, res = go(share_c=0.39)
    assert any(b.startswith("A-CH") for b in bad) and not res["A-CH"]["ok"] and res["A-NZ"]["ok"]
    bad, res = go(share_a=0.41, share_c=0.41)
    assert bad == []
    bad, res = go(share_a="den<0")
    assert any(b.startswith("A-NZ") for b in bad), "доля ≥ 0,40 при ē(GT) > ē(F^½) не принимается"
    bad, res = go(pure=0.05, share_a=0.9)
    assert not res["A-PURE"]["ok"] and any(b.startswith("A-PURE") for b in bad) and res["A-NZ"]["ok"], "ē(GT) = 0,1 хуже чистого канала 0,05 при доле 0,9"


def test_pure_is_strict_and_b8_thresholds_first5_and_all_50(monkeypatch, syn):
    cfg = CH.CFG["admit"]
    monkeypatch.setattr(P, "inp", lambda: {})

    def go(**kw):
        monkeypatch.setattr(S, "repeat", fake_repeat(**kw))
        return syn(cfg, 2)
    bad, res = go(pure=0.5, share_a=0.5)
    assert not res["A-PURE"]["ok"], "ē(GT) = ē(pure) — не лучше (строго)"
    bad, res = go(pure=0.5000001, share_a=0.5)
    assert res["A-PURE"]["ok"]
    bad, res = go(c=lambda s: 0.5)
    assert res["A-B8"]["ok"] and bad == [], "ровно 0,50 % допускается (≤)"
    bad, res = go(c=lambda s: 0.5001)
    assert not res["A-B8"]["ok"] and any(b.startswith("A-B8:") for b in bad) and any(b.startswith("A-B8w") for b in bad)
    bad, res = go(c=lambda s: 0.1 if s < 93805 else 0.9)
    assert any(b.startswith("A-B8w") for b in bad) and not any(b.startswith("A-B8:") for b in bad) and abs(res["A-B8"]["b8w_all"] - 0.82) < 1e-12 and not res["A-B8"]["ok"]
    bad, res = go(c=lambda s: 0.9 if s < 93805 else 0.1)
    assert any(b.startswith("A-B8:") for b in bad) and not any(b.startswith("A-B8w") for b in bad) and abs(res["A-B8"]["b8_first5"] - 0.9) < 1e-12
    assert len(res["A-B8"]["groups"]) == 10 and len(res["A-B8"]["per_seed"]) == 50


def test_A_F_collects_any_nonfinite_run_in_any_world(monkeypatch, syn):
    cfg = CH.CFG["admit"]
    monkeypatch.setattr(P, "inp", lambda: {})
    for w, sd in (("a", 93710), ("b", 93820), ("c", 93900), ("g_cal", 93955), ("g_stress", 93965), ("g_inj", 93975)):
        monkeypatch.setattr(S, "repeat", fake_repeat(finite=lambda ww, s, w=w, sd=sd: not (ww == w and s == sd)))
        bad, res = syn(cfg, 2)
        assert ["A-F %s seed %d" % (w, sd)] == [b for b in bad if b.startswith("A-F")] and not res["A-F"]["ok"], w


def test_syn_runs_only_the_declared_seeds_per_world(monkeypatch, syn):
    cfg = CH.CFG["admit"]
    seen = []
    base = fake_repeat()

    def rep(i, k, w, seed, run_gt=True):
        seen.append((w, seed, k, run_gt))
        return base(i, k, w, seed, run_gt)
    monkeypatch.setattr(P, "inp", lambda: {})
    monkeypatch.setattr(S, "repeat", rep)
    syn(cfg, 3)
    assert [s for _, s, _, _ in seen] == list(range(93700, 93980)) and all(k == 3 and g for _, _, k, g in seen)
    assert [w for w, s, _, _ in seen if 93800 <= s < 93850] == ["b"] * 50


# ---- настройка (T1) ----
def fake_tune(gaps, sd=1e-6, sp=-0.3, q_or=1.0):
    """gaps[k] — ḡ мира; sp — целевая доля чистого канала share(pure) = (ē(½) − ē(pure))/(ē(½) − ē(or))."""
    def rep(i, k, w, seed, run_gt=True):
        assert w == "a" and run_gt is False, "настройка не запускает GT"
        assert 93600 <= seed <= 93639
        pv = 1.0 + gaps[k] - sp * gaps[k]
        e = dict(half=1.0 + gaps[k] + (sd if seed % 2 else -sd), ctrl=0.5, p00=pv, p01=pv, p10=pv, p11=pv)
        e["or"] = 1.0
        return dict(e=e, q=dict(e), q_or=q_or)
    return rep


def run_tune(env, monkeypatch, rep):
    CH.TUNE.unlink()
    monkeypatch.setattr(P, "inp", lambda: {})
    monkeypatch.setattr(S, "repeat", rep)
    rc = CH.tune()
    return rc, json.loads(CH.TUNE.read_text(encoding="utf-8"))


def test_tune_picks_smallest_k_with_half_percent_of_q_or_and_checks_validity(env, monkeypatch):
    # допускаем, что сторож автоиспользования выше подменён: здесь `S.repeat` задаётся вручную, GT нет
    rc, rec = run_tune(env, monkeypatch, fake_tune({1: 0.004, 2: 0.006, 3: 0.02, 4: 0.03}))
    assert rec["k"] == 2 and rec["boundary"] is False and rc == 0 and rec["valid"] is True and rec["seeds"] == [93600, 93639]
    rc, rec = run_tune(env, monkeypatch, fake_tune({1: 0.00501, 2: 0.006, 3: 0.02, 4: 0.03}))
    assert rec["k"] == 1, "0,501 % Q_or ≥ 0,5 % — достаточно"
    rc, rec = run_tune(env, monkeypatch, fake_tune({1: 0.00499, 2: 0.006, 3: 0.02, 4: 0.03}))
    assert rec["k"] == 2, "0,499 % Q_or < 0,5 % — k = 1 не годен"
    rc, rec = run_tune(env, monkeypatch, fake_tune({1: 0.001, 2: 0.002, 3: 0.003, 4: 0.004}))
    assert rec["k"] == 4 and rec["boundary"] is True
    rc, rec = run_tune(env, monkeypatch, fake_tune({1: 0.006, 2: 0.006, 3: 0.02, 4: 0.03}, sd=0.05))
    assert rc == 1 and rec["valid"] is False, "ḡ − 1,645·sd/√40 ≤ 0 — мир негоден"
    rc, rec = run_tune(env, monkeypatch, fake_tune({1: 0.006, 2: 0.006, 3: 0.02, 4: 0.03}, sp=0.3))
    assert rc == 1 and rec["valid"] is False and 0.2 < rec["share_pure"] < 0.4, "чистый канал проходит (доля 0,3 > 0,2) ⇒ мир негоден"
    rc, rec = run_tune(env, monkeypatch, fake_tune({1: 0.006, 2: 0.006, 3: 0.02, 4: 0.03}, sp=0.19))
    assert rc == 0 and rec["valid"] is True and 0.1 < rec["share_pure"] <= 0.2, "доля 0,19 ≤ 0,2 — мир пригоден"


def test_tune_is_written_once_and_refuses_after_freeze_or_admit(env, monkeypatch):
    rc, rec = run_tune(env, monkeypatch, fake_tune({1: 0.006, 2: 0.006, 3: 0.02, 4: 0.03}))
    before = CH.TUNE.read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        CH.tune()
    assert CH.TUNE.read_text(encoding="utf-8") == before
    CH.TUNE.unlink()
    CH.FREEZE.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        CH.tune()
    assert not CH.TUNE.exists()


def test_static_tune_never_calls_gt_chain_and_runs_repeat_without_gt():
    import ast
    tree = ast.parse(H.modpath("chk").read_text(encoding="utf-8"))
    f = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "tune")
    calls = [n for n in ast.walk(f) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "repeat"]
    assert calls and all(any(k.arg == "run_gt" and getattr(k.value, "value", True) is False for k in c.keywords) for c in calls)
    assert not [n for n in ast.walk(f) if isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", "")) in ("pass_", "allow_real_g", "inputs_real")]


# ---- --lock-test, --pre, main ----
def test_lock_test_on_copies_passes_and_leaves_real_paths_untouched(tmp_path, monkeypatch):
    H.patch_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(CH, "SCR", tmp_path / "scr")
    monkeypatch.setitem(CH.CFG, "lock", dict(a=(93400,), b=(93401, 93402), c=(93403,), g_cal=(93404,), g_stress=(93405,), g_inj=(93406,)))
    monkeypatch.setattr(CH, "syn", real_syn())
    assert CH.lock_test() == []
    assert not CH.ADMIT.exists() and not CH.LOCK.exists()


def real_syn():
    src = H.modpath("chk").read_text(encoding="utf-8")
    import types
    mod = types.ModuleType("wgt_chk_syn_only")
    mod.__dict__.update({k: getattr(CH, k) for k in ("np", "S", "P", "NZ_MIN", "B8_MAX", "_world_ab")})
    exec(src[src.index("def syn("): src.index("def admit(")], mod.__dict__)
    return mod.syn


def test_main_usage_and_unknown_pre_name(capsys):
    assert CH.main([]) == 2 and CH.main(["--pre", "nonexistent"]) == 2


def test_pre_checks_pass_and_do_not_write(capsys, monkeypatch):
    monkeypatch.setattr(CH, "syn", real_syn())
    before = P.snapshot()
    rc = CH.main(["--pre"] if H.SLOW else ["--pre", "known"])
    out = capsys.readouterr().out
    assert rc == 0 and "только чтение: True" in out and "pre: ok" in out and P.snapshot() == before
    for name in ("deriv", "issued", "eta", "pit", "finite", "syn", "iso"):
        assert P.CHECKS[name]() == [], name
    assert P.snapshot() == before


def test_real_tree_check_modes_do_not_change_files():
    before = P.snapshot()
    CH.main(["--check"])
    CH.main(["--check-freeze"])
    CH.main(["--check-admit", "A-NZ"])
    assert P.snapshot() == before
