"""W12-ME, `wme_chk`: seeds допуска 65000…65309 без 65536 и их непересечение с разработкой (74xxx) и аудитом (81xxx); единственный допуск (замок `ADMIT.lock` до расчёта, повтор — отказ,
исключение оставляет замок, без подключения W12/ME — отказ до замка); sha файлов (`FILES_FIX`) и замыкания раздельно (класс № 192); условия допуска A-B8 / A-B8w / A-NZ / A-MV на заданных рядах.
Синтетика, tmp-каталоги, расчёт подменён заглушками (тяжёлый путь — в `wme_chk --lock-test`/`--admit`). Seeds 74940…74949 (где нужны). Мутанты — копии модуля (scratchpad `w12/me/mut_code/`)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_s = importlib.util.spec_from_file_location("wme_h_chk", Path(__file__).with_name("test_s18_wme_h.py"))
H = importlib.util.module_from_spec(_s)
_s.loader.exec_module(H)
from models_v2.s18 import w1_guard as GU  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import wme_chk as CK  # noqa: E402

WORLD = H.make_world(74940)
I = WORLD.I
N = len(I.d)
FIX_EXPECT = ["models_v2/s18/%s.py" % m for m in ("wme_data", "wme_model", "wme_walk", "wme_syn", "wme_chk")] + \
             ["docs/otchety/harj_struct/W12/ME/%s" % f for f in ("CARD.md", "DIFF.md", "REG.json", "GATES.md", "SEEDS.md", "RISKS.md")]


class Boom(Exception):
    pass


# ---------- seeds ----------

def chk_seeds(C):
    ad, sm, lk = C.CFG["admit"], C.CFG["smoke"], C.CFG["lock"]
    assert {k: (v[0], v[-1], len(v)) for k, v in ad.items()} == {"null": (65000, 65049, 50), "mem": (65100, 65119, 20), "har": (65200, 65209, 10), "stress": (65300, 65309, 10)}
    allad = [s for v in ad.values() for s in v]
    assert 65536 not in allad and len(set(allad)) == len(allad) and all(65000 <= s < 66000 for s in allad)
    dev = [s for v in list(sm.values()) + list(lk.values()) for s in v] + [C.PRE_TH, C.PRE_GRAD, C.PRE_PIT, C.PRE_CORR, C.PRE_MUT]
    assert len(set(dev)) == len(dev), "seeds разработки пересекаются между собой"
    assert all(74000 <= s <= 74999 for s in dev), "seeds разработки вне 74000…74999"
    assert not set(allad) & set(dev), "seeds допуска пересекаются с разработкой"
    assert not any(81000 <= s < 82000 for s in allad + dev), "seeds аудита 81xxx использованы"
    assert 65536 not in C._ADM and len(C._ADM) == 999


def test_seeds_honest():
    chk_seeds(CK)


@pytest.mark.parametrize("name,old,new", [
    ("admit_null_has_65536", "null=tuple(range(65000, 65050)), mem=tuple(range(65100, 65120))", "null=tuple(range(65500, 65550)), mem=tuple(range(65100, 65120))"),
    ("smoke_overlaps_admit", "\"smoke\": dict(null=tuple(range(74100, 74150))", "\"smoke\": dict(null=tuple(range(65000, 65050))"),
    ("smoke_overlaps_lock", "\"lock\": dict(null=(74500, 74501)", "\"lock\": dict(null=(74100, 74101)"),
    ("pre_seed_in_admit_range", "PRE_TH, PRE_GRAD, PRE_PIT, PRE_CORR, PRE_MUT = 74030, 74031, 74032, 74033, 74034", "PRE_TH, PRE_GRAD, PRE_PIT, PRE_CORR, PRE_MUT = 65100, 74031, 74032, 74033, 74034"),
    ("audit_seed_used", "har=tuple(range(65200, 65210)), stress=tuple(range(65300, 65310))),\n    \"smoke\"", "har=tuple(range(81200, 81210)), stress=tuple(range(65300, 65310))),\n    \"smoke\""),
    ("admit_mem_count", "mem=tuple(range(65100, 65120)), har=tuple(range(65200, 65210))", "mem=tuple(range(65100, 65110)), har=tuple(range(65200, 65210))"),
])
def test_seed_mutants_are_caught(name, old, new):
    try:
        C = H.mutant("wme_chk", old, new, name)
    except AssertionError as e:
        if "фрагмент" in str(e):
            raise
        return      # мутант не грузится: собственный assert модуля (seeds допуска ∈ _ADM) — пойман на импорте
    with pytest.raises(AssertionError):
        chk_seeds(C)


# ---------- допуск: замок, повтор, исключение, подключение ----------

@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(CK, "snapshot", lambda *a, **k: {"x": "1"})
    monkeypatch.setattr(CK, "syn", lambda cfg: ([], {"null_ME1": {"b8": 0.0}, "mem_ME1": {"share_oracle": 0.9}}))
    return tmp_path / "ADMIT.json", tmp_path / "ADMIT.lock"


def _quiet_pre(order=None, lock=None):
    def pre():
        if order is not None:
            order.append(lock.exists())
        return {}
    return pre


def test_admit_writes_lock_before_calculation_and_result_after(env):
    out, lock = env
    order = []
    rc = CK.admit(CK.CFG["lock"], out, lock, pre=_quiet_pre(order, lock))
    rec, lk = json.loads(out.read_text(encoding="utf-8")), json.loads(lock.read_text(encoding="utf-8"))
    assert rc == 0 and order == [True], "замок не существовал к началу расчёта"
    assert lk["v"] == "wme-lock-1" and rec["v"] == "wme-admit-1" and rec["admitted"] is True and rec["read_only"] is True
    assert lk["seeds"]["null"] == [74500, 74501] and set(lk["sha256"]) == {"files", "closure"} and list(lk["sha256"]["files"]) == FIX_EXPECT
    assert "models_v2/s18/cm_model.py" in lk["sha256"]["closure"] and all(len(v) == 64 for v in lk["sha256"]["files"].values())
    assert lock.stat().st_mtime <= out.stat().st_mtime


@pytest.mark.parametrize("have", ["both", "lock", "out"])
def test_admit_repeat_refused_before_calculation(env, have):
    out, lock = env
    if have in ("both", "lock"):
        lock.write_text("x")
    if have in ("both", "out"):
        out.write_text("{}")
    snap = (out.exists(), lock.exists(), lock.read_text() if lock.exists() else None)
    with pytest.raises(SystemExit):
        CK.admit(CK.CFG["lock"], out, lock, pre=lambda: (_ for _ in ()).throw(Boom("расчёт начат")))
    assert (out.exists(), lock.exists(), lock.read_text() if lock.exists() else None) == snap, "повтор изменил файлы"


def test_admit_exception_in_calculation_leaves_lock_and_blocks_repeat(env, monkeypatch):
    out, lock = env

    def boom():
        raise Boom("исключение в середине допуска")
    with pytest.raises(Boom):
        CK.admit(CK.CFG["lock"], out, lock, pre=boom)
    assert lock.exists() and not out.exists(), "замок снят или записан результат после исключения"
    with pytest.raises(SystemExit):
        CK.admit(CK.CFG["lock"], out, lock, pre=lambda: (_ for _ in ()).throw(Boom("повторный расчёт")))
    # исключение в синтетике (после pre) — то же
    out2, lock2 = out.with_name("B.json"), out.with_name("B.lock")
    monkeypatch.setattr(CK, "syn", lambda cfg: (_ for _ in ()).throw(Boom("синтетика упала")))
    with pytest.raises(Boom):
        CK.admit(CK.CFG["lock"], out2, lock2, pre=_quiet_pre())
    assert lock2.exists() and not out2.exists()


def test_admit_not_connected_refuses_before_lock(env, monkeypatch):
    out, lock = env
    monkeypatch.setitem(GU.WAVE_TEAMS, "W12", ("AG", "RK", "CL"))
    assert CK.connected() is False
    monkeypatch.setattr(CK, "_pre", lambda: (_ for _ in ()).throw(Boom("расчёт начат без подключения")))
    with pytest.raises(SystemExit):
        CK.admit(CK.CFG["lock"], out, lock)
    assert not lock.exists() and not out.exists(), "без подключения замок записан"
    monkeypatch.setitem(GU.WAVE_TEAMS, "W12", ("AG", "ME", "RK", "CL"))
    assert CK.connected() is True


def test_admit_result_not_admitted_when_pre_or_syn_fail_or_not_read_only(env, monkeypatch):
    out, lock = env
    assert CK.admit(CK.CFG["lock"], out, lock, pre=lambda: {"nest": ["x"], "pit": []}) == 1
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["admitted"] is False and rec["fail"] == {"nest": ["x"]}
    out.unlink(), lock.unlink()
    monkeypatch.setattr(CK, "syn", lambda cfg: (["A-NZ ME1: доля"], {}))
    assert CK.admit(CK.CFG["lock"], out, lock, pre=_quiet_pre()) == 1 and json.loads(out.read_text(encoding="utf-8"))["fail"] == {"syn": ["A-NZ ME1: доля"]}
    out.unlink(), lock.unlink()
    monkeypatch.setattr(CK, "syn", lambda cfg: ([], {}))
    cnt = iter(range(100))
    monkeypatch.setattr(CK, "snapshot", lambda *a, **k: {"x": str(next(cnt))})
    assert CK.admit(CK.CFG["lock"], out, lock, pre=_quiet_pre()) == 1
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["read_only"] is False and rec["admitted"] is False, "изменение охраняемых файлов в ходе допуска не блокирует"


def test_main_admit_uses_battle_config_and_paths(monkeypatch):
    got = []
    monkeypatch.setattr(CK, "admit", lambda cfg, out, lock, pre=None: got.append((cfg, out, lock)) or 0)
    assert CK.main(["--admit"]) == 0
    assert got == [(CK.CFG["admit"], CK.ADMIT, CK.LOCK)] and CK.ADMIT.name == "ADMIT.json" and CK.LOCK.name == "ADMIT.lock"


def chk_admit_behaviour(C, tmp_path, monkeypatch):
    """Все свойства допуска одним прогоном — для мутантов (любое нарушение → AssertionError)."""
    monkeypatch.setattr(C, "snapshot", lambda *a, **k: {"x": "1"})
    monkeypatch.setattr(C, "syn", lambda cfg: ([], {}))
    d = tmp_path
    out, lock = d / "a.json", d / "a.lock"
    order = []
    C.admit(C.CFG["lock"], out, lock, pre=lambda: order.append(lock.exists()) or {})
    assert order == [True], "замок не до расчёта"
    for have in ("both", "lock"):
        out2, lock2 = d / ("r_" + have + ".json"), d / ("r_" + have + ".lock")
        lock2.write_text("x")
        if have == "both":
            out2.write_text("{}")
        called = []
        try:
            C.admit(C.CFG["lock"], out2, lock2, pre=lambda: called.append(1) or {})
        except SystemExit:
            pass
        assert not called, "расчёт начат при существующем %s" % have
    out3, lock3 = d / "c.json", d / "c.lock"
    try:
        C.admit(C.CFG["lock"], out3, lock3, pre=lambda: (_ for _ in ()).throw(Boom("x")))
    except Boom:
        pass
    assert lock3.exists() and not out3.exists(), "исключение: замок снят"
    out4, lock4 = d / "d.json", d / "d.lock"
    C.admit(C.CFG["lock"], out4, lock4, pre=lambda: {"nest": ["x"]})
    assert json.loads(out4.read_text(encoding="utf-8"))["admitted"] is False, "провал pre не блокирует допуск"
    monkeypatch.setattr(C, "syn", lambda cfg: (["bad"], {}))
    out5, lock5 = d / "e.json", d / "e.lock"
    C.admit(C.CFG["lock"], out5, lock5, pre=lambda: {})
    assert json.loads(out5.read_text(encoding="utf-8"))["admitted"] is False, "провал синтетики не блокирует допуск"
    monkeypatch.setitem(GU.WAVE_TEAMS, "W12", ("AG",))
    monkeypatch.setattr(C, "_pre", lambda: (_ for _ in ()).throw(Boom("расчёт без подключения")))
    out6, lock6 = d / "f.json", d / "f.lock"
    try:
        C.admit(C.CFG["lock"], out6, lock6)
    except SystemExit:
        pass
    assert not lock6.exists(), "без подключения замок записан / расчёт начат"
    monkeypatch.setitem(GU.WAVE_TEAMS, "W12", ("AG", "ME"))
    got = []
    monkeypatch.setattr(C, "admit", lambda cfg, o, l, pre=None: got.append(cfg) or 0)
    C.main(["--admit"])
    assert got == [C.CFG["admit"]], "--admit не на боевой конфигурации"


def test_admit_honest_behaviour(tmp_path, monkeypatch):
    chk_admit_behaviour(CK, tmp_path, monkeypatch)


LOCK_W = "lock.write_text(json.dumps({\"v\": \"wme-lock-1\""
ADMIT_MUT = {
    "repeat_ignores_lock": ([("if out.exists() or lock.exists():", "if out.exists():")], ""),
    "lock_removed_before_calc": ([("print(\"замок %s записан до расчёта\" % lock.name)", "lock.unlink()")], ""),
    "lock_after_calc": ([(LOCK_W, "_noop(json.dumps({\"v\": \"wme-lock-1\""), ("    out.write_text(json.dumps(rec,", "    lock.write_text(\"late\")\n    out.write_text(json.dumps(rec,")], "\n_noop = lambda *a, **k: None\n"),
    "lock_removed_on_exception": ([("    bad = (pre or _pre)()\n", "    try:\n        bad = (pre or _pre)()\n    except Exception:\n        lock.unlink()\n        raise\n")], ""),
    "connected_not_checked": ([("if pre is None and not connected():", "if False:")], ""),
    "ok_ignores_pre": ([("ok = ro and not any(bad.values())\n    rec = {", "ok = ro and not any(v for k, v in bad.items() if k == 'syn')\n    rec = {")], ""),
    "ok_ignores_syn": ([("bad[\"syn\"] = b", "bad[\"syn\"] = []")], ""),
    "main_admit_wrong_cfg": ([("return admit(CFG[\"admit\"], ADMIT, LOCK)", "return admit(CFG[\"smoke\"], ADMIT, LOCK)")], ""),
}


@pytest.mark.parametrize("name", sorted(ADMIT_MUT))
def test_admit_mutants_are_caught(name, tmp_path, monkeypatch):
    pairs, extra = ADMIT_MUT[name]
    C = H.mutant_multi("wme_chk", pairs, "adm_" + name, extra)
    with pytest.raises((AssertionError, SystemExit, Boom)):
        chk_admit_behaviour(C, tmp_path, monkeypatch)


# ---------- sha: файлы и замыкание раздельно, не затирают друг друга (№ 192) ----------

def chk_shas(C, tmp_path, monkeypatch):
    assert C.FILES_FIX == FIX_EXPECT, "список замораживаемых файлов ≠ ожидаемому"
    monkeypatch.setattr(C, "closure", lambda: {f: "FAKE" for f in C.FILES_FIX})
    s = C._shas()
    assert set(s) == {"files", "closure"} and all(s["files"][f] != "FAKE" for f in C.FILES_FIX), "closure затирает sha файлов"
    root = tmp_path / "root"
    for f in C.FILES_FIX:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text("a")
    monkeypatch.setattr(C, "ROOT", root)
    a = C._shas()["files"]
    (root / C.FILES_FIX[2]).write_text("b")
    b = C._shas()["files"]
    assert [f for f in C.FILES_FIX if a[f] != b[f]] == [C.FILES_FIX[2]], "sha не отслеживает правку ровно одного файла"
    (root / C.FILES_FIX[-1]).unlink()
    assert C._shas()["files"][C.FILES_FIX[-1]] == "нет"


def test_shas_honest(tmp_path, monkeypatch):
    chk_shas(CK, tmp_path, monkeypatch)


@pytest.mark.parametrize("name,old,new", [
    ("closure_overwrites_files", "return {\"files\": {f: _sha(ROOT / f) for f in FILES_FIX}, \"closure\": closure()}",
     "return {\"files\": {**{f: _sha(ROOT / f) for f in FILES_FIX}, **closure()}, \"closure\": closure()}"),
    ("sha_of_one_file_constant", "{f: _sha(ROOT / f) for f in FILES_FIX}, \"closure\"", "{f: _sha(ROOT / FILES_FIX[0]) for f in FILES_FIX}, \"closure\""),
    ("file_dropped", "\"RISKS.md\")]", "\"GATES.md\")]"),
])
def test_shas_mutants_are_caught(name, old, new, tmp_path, monkeypatch):
    C = H.mutant("wme_chk", old, new, name)
    with pytest.raises(AssertionError):
        chk_shas(C, tmp_path, monkeypatch)


# ---------- условия допуска: A-B8, A-B8w, A-NZ, A-MV на заданных рядах ----------

def _fake_series(F_of):
    cnt = {}
    act = np.arange(N) >= 300

    def _series(Y, var):
        i = cnt.get(var, 0)
        cnt[var] = i + 1
        th = np.r_[np.zeros(7), np.full(12, 0.5)] if var == "ME1" else np.zeros(19)
        return pd.DataFrame(dict(active=act, F=F_of(var, i))), [(300, N, dict(active=True, theta0=var != "ME1", theta=th))]
    return _series


def _null_bad(C, monkeypatch, e_of):
    monkeypatch.setattr(C, "_I", lambda: I)
    monkeypatch.setattr(C, "_series", _fake_series(lambda v, i: I.F0 * np.exp(e_of(v, i))))
    res = {}
    cfg = dict(null=tuple(range(74941, 74991)))
    return C._null(cfg, res), res


def _c_of(e):
    Y = KS.null({"F0": I.F0}, 74941)
    a = np.arange(N) >= 300
    return 100.0 * (KS.qlike(Y[a], I.F0[a] * np.exp(e)) / KS.qlike(Y[a], I.F0[a]) - 1.0)


def chk_b8(C, monkeypatch):
    assert not _null_bad(C, monkeypatch, lambda v, i: 0.0)[0], "честный нулевой мир отказан"
    c = _c_of(0.07)
    assert 0.5 < c < 50, "калибровка теста: c_s = %.3f" % c
    bad, res = _null_bad(C, monkeypatch, lambda v, i: 0.07 if i < 5 and v != "ME1u" else 0.0)       # первые 5 плохи, среднее по 50 ≤ 0,5
    assert any(b.startswith("A-B8 ME1:") for b in bad) and not any(b.startswith("A-B8w ME1:") for b in bad), "A-B8 по первым 5: %s" % bad
    bad, res = _null_bad(C, monkeypatch, lambda v, i: 0.0 if i < 5 or v == "ME1u" else 0.07)     # первые 5 в норме, среднее по 50 > 0,5
    assert any(b.startswith("A-B8w ME1:") for b in bad) and not any(b.startswith("A-B8 ME1:") for b in bad), "A-B8w по 50: %s" % bad
    assert not any(b.endswith("ME1u") or "ME1u" in b for b in bad), "ME1u справочно, не условие"
    bad, _ = _null_bad(C, monkeypatch, lambda v, i: 0.07 if v == "ME1a" else 0.0)
    assert any("ME1a" in b for b in bad), "ME1a — тоже обязательная"
    assert abs(_null_bad(C, monkeypatch, lambda v, i: 0.07)[1]["null_ME1"]["per_seed"][0] - _c_of(0.07)) < 1e-5, "c_s не по формуле 100·(Q(F)/Q(F⁰) − 1)"


def test_b8_honest(monkeypatch):
    chk_b8(CK, monkeypatch)


@pytest.mark.parametrize("name,old,new", [
    ("b8_relaxed", "B8_MAX, NZ_MIN, SH_MIN, SD_MIN = 0.50, 0.40, 0.50, 0.25", "B8_MAX, NZ_MIN, SH_MIN, SD_MIN = 5.0, 0.40, 0.50, 0.25"),
    ("b8_check_off", "bad += [] if r[\"b8\"] <= B8_MAX else", "bad += [] if True else"),
    ("b8w_check_off", "bad += [] if r[\"mean_all\"] <= B8_MAX else", "bad += [] if True else"),
    ("b8w_on_first_five", "bad += [] if r[\"mean_all\"] <= B8_MAX else", "bad += [] if r[\"b8\"] <= B8_MAX else"),
    ("cost_inverted", "cost[v].append(100.0 * (_q(Y, F, a) / _q(Y, I.F0, a) - 1.0))", "cost[v].append(100.0 * (_q(Y, I.F0, a) / _q(Y, F, a) - 1.0))"),
    ("cost_vs_wrong_base", "cost[v].append(100.0 * (_q(Y, F, a) / _q(Y, I.F0, a) - 1.0))", "cost[v].append(100.0 * (_q(Y, F, a) / _q(Y, np.exp(I.lnc_rck), a) - 1.0))"),
    ("first_group_ten", "N_B8, N_U = 5, 5", "N_B8, N_U = 10, 5"),
    ("me1a_not_required", "MAIN, TWO = \"ME1\", (\"ME1\", \"ME1a\")", "MAIN, TWO = \"ME1\", (\"ME1\",)"),
])
def test_b8_mutants_are_caught(name, old, new, monkeypatch):
    C = H.mutant("wme_chk", old, new, name)
    with pytest.raises(AssertionError):
        chk_b8(C, monkeypatch)


def _world_bad(C, monkeypatch, wn, F_of):
    monkeypatch.setattr(C, "_I", lambda: I)
    monkeypatch.setattr(C, "_series", _fake_series(F_of))
    res = {}
    return C._world(dict(mem=tuple(range(74941, 74961)), har=(74961,), stress=(74962,)), wn, res), res


def chk_nz_mv(C, monkeypatch):
    orc = np.exp(C.SY.lnf_world(I, C.SY.theta_mem()))
    f_of = lambda s: (lambda v, i: I.F0 * (orc / I.F0) ** s if v == "ME1" else I.F0)
    bad, res = _world_bad(C, monkeypatch, "mem", f_of(1.0))
    assert not bad and res["mem_ME1"]["share_oracle"] > 0.99, "оракул как ME1 — A-NZ и A-MV пройдены: %s" % bad
    bad, res = _world_bad(C, monkeypatch, "mem", f_of(0.0))
    assert any(b.startswith("A-NZ") for b in bad), "ME1 = F⁰ (доля 0) — A-NZ обязан падать"
    sh = {s: _world_bad(C, monkeypatch, "mem", f_of(s))[1]["mem_ME1"]["share_oracle"] for s in np.arange(0.2, 0.9, 0.1)}
    mid = [s for s, v in sh.items() if 0.1 < v < 0.38]
    assert mid, "калибровка: нет s с долей в (0,10; 0,38): %s" % sh
    assert any(b.startswith("A-NZ") for b in _world_bad(C, monkeypatch, "mem", f_of(mid[0]))[0]), "доля < 0,40 пропущена"
    worse = lambda v, i: np.exp(np.log(I.F0) + 0.5) if v == "ME1" else I.F0
    assert any(b.startswith("A-NZ") for b in _world_bad(C, monkeypatch, "mem", worse)[0]), "ME1 хуже F⁰ (q ≥ q_F0) не отказан"
    # оракул хуже F⁰ (m_orc > m0), ME1 ещё хуже: доля формально > 0,40, но q ≥ q_F0 — A-NZ обязан падать
    monkeypatch.setattr(C.SY, "oracle", lambda I_, w: I_.F0 * np.exp(0.3))
    assert any(b.startswith("A-NZ") for b in _world_bad(C, monkeypatch, "mem", lambda v, i: I.F0 * np.exp(0.5) if v == "ME1" else I.F0)[0]), "ME1 хуже F⁰ при худшем оракуле не отказан"
    monkeypatch.undo()
    bad, res = _world_bad(C, monkeypatch, "har", f_of(0.0))
    assert not bad, "har — диагностика, не условие: %s" % bad
    # A-MV: θ = 0 во всех месяцах (ветвь мертва) → падает, даже если доля оракула высока
    monkeypatch.setattr(C, "_series", _fake_series(f_of(1.0)))
    dead = lambda Y, var: (lambda df, parts: (df, [(a, b, dict(r, theta0=True)) for a, b, r in parts]))(*_fake_series(f_of(1.0))(Y, var))
    monkeypatch.setattr(C, "_series", dead)
    assert any(b.startswith("A-MV") for b in C._world(dict(mem=tuple(range(74941, 74951))), "mem", {})), "ветвь мертва (θ = 0 везде) — A-MV обязан падать"
    still = lambda Y, var: (lambda df, parts: (df, [(a, b, dict(r, theta=np.zeros(19))) for a, b, r in parts]))(*_fake_series(f_of(1.0))(Y, var))
    monkeypatch.setattr(C, "_series", still)
    assert any(b.startswith("A-MV") for b in C._world(dict(mem=tuple(range(74941, 74951))), "mem", {})), "логиты не двигаются — A-MV обязан падать"
    same = lambda v, i: I.F0 * (orc / I.F0) ** 1.0
    assert any(b.startswith("A-MV") for b in _world_bad(C, monkeypatch, "mem", same)[0]), "ME1 ≡ ME1a (sd разности 0) — A-MV обязан падать"


def test_nz_mv_honest(monkeypatch):
    chk_nz_mv(CK, monkeypatch)


@pytest.mark.parametrize("name,old,new", [
    ("nz_relaxed", "B8_MAX, NZ_MIN, SH_MIN, SD_MIN = 0.50, 0.40, 0.50, 0.25", "B8_MAX, NZ_MIN, SH_MIN, SD_MIN = 0.50, 0.05, 0.50, 0.25"),
    ("nz_without_q_check", "share >= NZ_MIN and mv < m0", "share >= NZ_MIN"),
    ("mv_relaxed", "MV_ON, MV_MOVE, MV_LOGIT, MV_SD = 0.25, 0.50, 0.05, 0.002", "MV_ON, MV_MOVE, MV_LOGIT, MV_SD = 0.0, 0.0, 0.05, 0.0"),
    ("mv_check_off", "r[\"months_on\"] >= MV_ON and r[\"moved\"] >= MV_MOVE and r[\"sd_me1_me1a\"] >= MV_SD", "True"),
    ("share_sign", "share = (m0 - mv) / (m0 - mo) if m0 != mo else float(\"nan\")", "share = (mv - m0) / (m0 - mo) if m0 != mo else float(\"nan\")"),
    ("nz_on_har", "cond = wn == \"mem\" and v == MAIN", "cond = wn in (\"mem\", \"har\") and v == MAIN"),
    ("moved_on_deltas", "np.max(np.abs(r[\"theta\"][7:19])) >= MV_LOGIT", "np.max(np.abs(r[\"theta\"][0:7])) >= MV_LOGIT"),
])
def test_nz_mv_mutants_are_caught(name, old, new, monkeypatch):
    C = H.mutant("wme_chk", old, new, name)
    with pytest.raises(AssertionError):
        chk_nz_mv(C, monkeypatch)
