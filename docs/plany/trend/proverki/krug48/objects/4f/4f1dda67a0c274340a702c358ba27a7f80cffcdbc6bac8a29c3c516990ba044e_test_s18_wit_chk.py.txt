"""W14-IT, тестировщик: `wit_chk` — фиксация и единственный допуск (P13, A1), `wit_run` — изоляция и отказы (P11). Все допуски и фиксации — на копиях в tmp_path (`H.patch_paths`): боевые `IT/FREEZE.json`, `ADMIT.*`, выход `W14/IT` не создаются
(автоиспользуемый сторож); расчёт `syn` и проверки `P.run_pre` подменены заглушками (никаких seeds, ни тестовых, ни проверочных). `--admit` и `--freeze` боевые не запускаются. Известные дефекты — `xfail(strict=True)`."""
import ast
import json

import numpy as np
import pandas as pd
import pytest

import s18_wit_helpers as H

CH, P, RUN, T = H.CH, H.P, H.RUN, H.T


@pytest.fixture(autouse=True)
def _guard(monkeypatch):
    monkeypatch.setattr(CH, "syn", lambda cfg, k: (_ for _ in ()).throw(AssertionError("настоящий syn вызван")))
    monkeypatch.setattr(P, "run_pre", lambda names=None: (_ for _ in ()).throw(AssertionError("настоящие проверки --pre вызваны")))
    before = H.real_state()
    yield
    assert H.real_state() == before and T.ALLOW_REAL_IT[0] is False, "боевые замок/допуск/эталон/выход не должны появляться или меняться"


class Env:
    def __init__(self, tmp, mp):
        self.tmp, self.mp, self.calls = tmp, mp, []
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
        self.mp.setattr(CH.P, "run_pre", pre or (lambda names=None: self.calls.append("pre") or {}))
        return CH.admit(cfg or CH.CFG["admit"], CH.ADMIT, CH.LOCK)

    def refused(self, what, **kw):
        state = (CH.LOCK.exists(), CH.ADMIT.exists())
        with pytest.raises(SystemExit):
            self.admit(**kw)
        assert self.calls == [] and (CH.LOCK.exists(), CH.ADMIT.exists()) == state, "расчёт, замок или результат при отказе: %s" % what

    def snap(self, skip=()):
        return {p.name: p.read_bytes() for p in self.tmp.iterdir() if p.name not in skip}


@pytest.fixture
def env(tmp_path, monkeypatch):
    return Env(tmp_path, monkeypatch)


# ---------------- seeds, пороги, список фиксации ----------------
def test_seeds_are_exactly_the_declared_sets_and_checked_before_lock(env):
    a = CH.CFG["admit"]
    exp = dict(a=(94700, 94800), b=(94800, 94850), c=(94850, 94950), g_cal=(94950, 94960), g_stress=(94960, 94970), g_inj=(94970, 94980))
    assert {k: (v[0], v[-1] + 1) for k, v in a.items()} == exp and all(list(v) == list(range(x, y)) for (x, y), v in zip(exp.values(), a.values()))
    txt = (H.IT_DOC / "SEEDS.md").read_text(encoding="utf-8")
    for x, y in exp.values():
        assert "%d–%d" % (x, y - 1) in txt
    assert CH._seeds_ok(a)
    env.freeze()
    bad = [dict(a, a=tuple(range(94701, 94801))), dict(a, a=a["a"][:-1]), dict(a, g_inj=a["g_inj"] + (94980,)), dict(a, a=tuple(range(94400, 94500))), dict(a, b=a["c"], c=a["b"] + a["c"][50:]),
           dict(a, a=a["a"][:-1] + (94700,)), dict(a, c=tuple(reversed(a["c"]))), {k: v for k, v in a.items() if k != "g_cal"}]
    for i, cfg in enumerate(bad):
        assert not CH._seeds_ok(cfg), i
        env.refused("seeds %d" % i, cfg=cfg)


def test_thresholds_are_imported_from_gt_and_files_fix_list_is_complete():
    assert CH.NZ_MIN == CH.GC.NZ_MIN == 0.40 and CH.B8_MAX == CH.GC.B8_MAX == 0.50
    want = ["models_v2/s18/wit_%s.py" % m for m in ("core", "syn", "pre", "chk", "run")] + ["docs/otchety/harj_struct/IT/%s" % f for f in ("CARD.md", "SEEDS.md", "GATES.md", "DUP.md", "REG.json")] + ["docs/otchety/harj_struct/GT/TUNE.json"]
    assert CH.FILES_FIX == want and all((H.ROOT / f).exists() for f in want)
    t = json.loads((H.ROOT / "docs/otchety/harj_struct/GT/TUNE.json").read_text(encoding="utf-8"))
    assert t.get("valid") is True and t.get("k") == 2 and CH._tune_k() == 2, "k = 2 из GT/TUNE.json (только чтение)"
    assert all(CH.CFG["lock"][w][0] < 94400 for w in CH.CFG["lock"]), "seeds --lock-test вне диапазонов тестов и проверки"


# ---------------- отказы до замка ----------------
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
    env.tune(True, k=3)
    env.refused("k ≠ 2")
    CH.TUNE.unlink()
    env.refused("нет TUNE.json")
    env.tune(True)
    CH.ADMIT.write_text("{}", encoding="utf-8")
    env.refused("ADMIT.json существует")
    CH.ADMIT.unlink()
    CH.LOCK.write_text('{"v": "old"}', encoding="utf-8")
    env.refused("замок существует")
    assert CH.LOCK.read_text(encoding="utf-8") == '{"v": "old"}'
    CH.LOCK.unlink()
    assert env.admit() == 0 and env.calls == ["pre", ("syn", 2)], "честный путь проходит после снятия причин (k — из TUNE.json)"


@pytest.mark.parametrize("how", ["absent", "other_team"])
def test_wave_not_connected_refuses_before_lock(env, how):
    env.freeze()
    assert CH.connected() is True, "в дереве W14 = (IT,) подключена"
    if how == "absent":
        env.mp.delitem(CH.GU.WAVE_TEAMS, "W14")
    else:
        env.mp.setitem(CH.GU.WAVE_TEAMS, "W14", ("GT",))
    assert CH.connected() is False
    env.refused("волна не подключена")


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
    assert rec["v"] == "wit-freeze-1" and set(rec["sha256"]) == {"files", "closure"} and list(rec["sha256"]["files"]) == [str(env.f)] and rec["sha256"]["closure"] == {"mod.py": "c1"}
    before = fr.read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        CH.freeze()
    assert fr.read_text(encoding="utf-8") == before, "повторный --freeze — отказ, файл не тронут"
    fr.unlink()
    CH.ADMIT.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        CH.freeze()
    CH.ADMIT.unlink()
    CH.LOCK.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        CH.freeze()
    assert not fr.exists(), "--freeze при существующем ADMIT.* — отказ"


def test_freeze_diff_format_check(env):
    env.freeze()
    rec = json.loads(CH.FREEZE.read_text(encoding="utf-8"))
    for bad in (dict(rec, v="x"), dict(rec, sha256={"files": rec["sha256"]["files"]}), dict(rec, sha256=dict(rec["sha256"], files={"other": "1"}))):
        CH.FREEZE.write_text(json.dumps(bad), encoding="utf-8")
        assert CH.freeze_diff() and "формат" in CH.freeze_diff()[0]
        env.refused("формат эталона")


# ---------------- замок, исключения, снимок ----------------
def test_lock_precedes_first_calculation_and_is_not_removed_by_exception(env):
    env.freeze()
    order = []
    assert env.admit(pre=lambda names=None: order.append(CH.LOCK.exists()) or {}) == 0 and order == [True], "замок существует к началу первого расчёта"
    lk, rec = json.loads(CH.LOCK.read_text(encoding="utf-8")), json.loads(CH.ADMIT.read_text(encoding="utf-8"))
    assert lk["v"] == "wit-lock-1" and lk["k"] == 2 and set(lk["sha256"]) == {"files", "closure"} and rec["admitted"] is True and rec["read_only"] is True and rec["seeds"] == lk["seeds"]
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
    with pytest.raises(RuntimeError):
        env.admit(**(dict(pre=boom) if where == "pre" else dict(syn=boom)))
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
    assert env.admit(pre=lambda names=None: {"nest": ["подложено"]}) == 1 and json.loads(CH.ADMIT.read_text(encoding="utf-8"))["fail"]["nest"] == ["подложено"]


def test_snapshot_is_by_union_of_keys_new_changed_and_deleted_files_are_caught(env):
    env.freeze()

    def create(c, k):
        (env.tmp / "NEW_OUTPUT.csv").write_text("x", encoding="utf-8")
        return [], {}
    assert env.admit(syn=create) == 1
    rec = json.loads(CH.ADMIT.read_text(encoding="utf-8"))
    assert rec["read_only"] is False and rec["admitted"] is False and any("NEW_OUTPUT.csv" in f for f in rec["changed_files"]), "новый файл ловится (объединение ключей)"
    for nm, act in (("TUNE.json", lambda: CH.TUNE.write_text(json.dumps({"valid": True, "k": 9}), encoding="utf-8")), ("f1.txt-del", env.f.unlink), ("FREEZE-del", CH.FREEZE.unlink)):
        CH.ADMIT.unlink()
        CH.LOCK.unlink()
        (env.tmp / "NEW_OUTPUT.csv").unlink(missing_ok=True)
        env.f.write_text("A", encoding="utf-8")
        env.tune(True)
        if not CH.FREEZE.exists():
            env.freeze()
        assert env.admit(syn=lambda c, k, act=act: (act(), ([], {}))[1]) == 1, nm
        rec = json.loads(CH.ADMIT.read_text(encoding="utf-8"))
        assert rec["read_only"] is False and rec["admitted"] is False and rec["changed_files"], nm


# ---------------- только чтение ----------------
def test_check_freeze_and_check_modes_only_read(env):
    snap0 = env.snap()
    assert CH.main(["--check-freeze"]) == 1 and CH.main(["--check"]) == 1, "нет эталона — расхождение"
    assert env.snap() == snap0, "--check и --check-freeze ничего не пишут и без эталона"
    env.freeze()
    snap = env.snap()
    assert CH.main(["--check-freeze"]) == 0 and CH.main(["--check"]) == 0
    assert env.snap() == snap
    env.f.write_text("Z", encoding="utf-8")
    assert CH.main(["--check-freeze"]) == 1 and CH.main(["--check"]) == 1
    assert env.snap(("f1.txt",)) == {k: v for k, v in snap.items() if k != "f1.txt"}


def test_check_admit_reads_only_and_maps_ok(env):
    assert CH.main(["--check-admit", "A-NZ"]) == 1
    CH.ADMIT.write_text(json.dumps({"result": {"A-NZ": {"ok": True}, "A-CH": {"ok": False}}}), encoding="utf-8")
    snap = CH.ADMIT.read_bytes()
    assert CH.main(["--check-admit", "A-NZ"]) == 0 and CH.main(["--check-admit", "A-CH"]) == 1 and CH.main(["--check-admit", "A-F"]) == 1
    assert CH.ADMIT.read_bytes() == snap


def test_main_usage_codes_and_main_guards_present():
    assert CH.main([]) == 2 and CH.main(["--pre", "нет_такой"]) == 2
    base = H.ROOT / "models_v2/s18"
    for m in ("chk", "run"):
        tree = ast.parse((base / ("wit_%s.py" % m)).read_text(encoding="utf-8"))
        assert any(isinstance(n, ast.If) and "__main__" in ast.unparse(n.test) for n in tree.body), "main-guard wit_%s (№ 187, 188)" % m


# ---------------- wit_run ----------------
@pytest.fixture
def run_env(tmp_path, monkeypatch):
    monkeypatch.setattr(RUN, "OUT", tmp_path / "W14" / "IT")
    monkeypatch.setattr(RUN, "FILE", tmp_path / "W14" / "IT" / "W14-IT1.parquet")
    return tmp_path


def test_run_compute_calls_require_first_nothing_else_and_writes_nothing_without_registration(run_env, monkeypatch):
    order = []

    def refuse(team, id_):
        order.append(("require", team, id_))
        raise SystemExit("W14-IT1: нет в реестре ALL_TRIALS.csv — счёт отказан")
    monkeypatch.setattr(RUN.REG, "require", refuse)
    monkeypatch.setattr(RUN.K, "inputs_real", lambda: order.append("inputs_real") or (_ for _ in ()).throw(AssertionError("реальные входы до require")))
    monkeypatch.setattr(RUN.T, "allow_real_it", lambda: order.append("allow") or (_ for _ in ()).throw(AssertionError("allow_real_it до require")))
    for fn in (RUN.compute, RUN.write):
        with pytest.raises(SystemExit):
            fn()
    assert order == [("require", "IT", "W14-IT1")] * 2 and not (run_env / "W14").exists() and not RUN.FILE.exists()
    assert T.ALLOW_REAL_IT[0] is False


def test_run_check_reports_list_not_exception_for_missing_wrong_n_and_refused_recompute(run_env, monkeypatch):
    monkeypatch.setattr(RUN, "compute", lambda: (_ for _ in ()).throw(AssertionError("check не должен пересчитывать при n ≠ 2198 или без файла")))
    assert RUN.check() == ["нет W14-IT1.parquet"]
    RUN.OUT.mkdir(parents=True)
    pd.DataFrame(dict(n_it=np.arange(5), q_eq_pi=np.ones(5, bool))).to_parquet(RUN.FILE, index=False)
    b = RUN.check()
    assert isinstance(b, list) and b == ["n = 5 ≠ 2198"] and RUN.N == 2198
    pd.DataFrame(dict(n_it=np.arange(2198), q_eq_pi=np.ones(2198, bool))).to_parquet(RUN.FILE, index=False)
    monkeypatch.setattr(RUN, "compute", lambda: (_ for _ in ()).throw(SystemExit("нет в реестре")))
    b = RUN.check()
    assert len(b) == 1 and "пересчёт отказан" in b[0]


def test_run_write_never_overwrites_different_content_and_does_not_rewrite_same(run_env, monkeypatch):
    df = pd.DataFrame(dict(d=np.arange(3), x=[1.0, 2.0, 3.0]))
    monkeypatch.setattr(RUN, "compute", lambda: df.copy())
    RUN.write()
    raw = RUN.FILE.read_bytes()
    RUN.write()
    assert RUN.FILE.read_bytes() == raw, "тот же результат — без перезаписи"
    monkeypatch.setattr(RUN, "compute", lambda: df.assign(x=[1.0, 2.0, 3.0000000001]))
    with pytest.raises(SystemExit):
        RUN.write()
    assert RUN.FILE.read_bytes() == raw, "иное содержимое — отказ, файл не тронут"


def test_run_main_without_flags_exits_and_writes_nothing(run_env, monkeypatch, capsys):
    import runpy
    import sys
    monkeypatch.setattr(sys, "argv", ["wit_run"])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(H.modpath("run")), run_name="__main__")
    assert "укажите" in str(e.value.code) and not (run_env / "W14").exists()
