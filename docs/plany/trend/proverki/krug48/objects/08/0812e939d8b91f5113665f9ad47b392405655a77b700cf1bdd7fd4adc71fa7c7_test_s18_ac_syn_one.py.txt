"""AC-SYN-T, тестировщик: проводка `ac_syn.one` (боевой путь № 182 в: `AC.ctx` → `al_rule.walk2`; один мир и один Z на повтор у истины и всех рядов, AC-M21, AC-M23; S-weak′ с Z cal, AC-M27; ряды по сценариям).
`AO.world`/`AC.world_rep`, `AC.ctx`, `AR.walk2`, `n1_check`, `AC.e_of` подменены (счёт и проверочный набор не запускаются). Z S-weak′: `z_of(name, r, kind)` без аргумента сценария, kind = cal как у S-mem′/S-int′/S-null′.
Боевые файлы не читаются и не пишутся."""
import inspect

import numpy as np
import pandas as pd
import pytest

import s18_ac_syn_helpers as H


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    H.restore()


def tables(n):
    df = pd.DataFrame(dict(refit_R=np.arange(n) // 200, active=True, tie=(np.arange(n) // 200) % 2 == 0, lam=0.1, gam_c=0.3, gam_p=0.2, F=np.full(n, 2.0), F_fr=np.full(n, 3.0)))
    return dict(old=df, new=df.assign(F=df["F"] * 1.1))


@pytest.fixture()
def stub(monkeypatch):
    S = H.syn()
    from models_v2.s18 import iv_syn as IS
    N, seen, worlds = S.AC.N, [], []

    def world(scen, name, r, z_kind=None, z_seed=None):
        kind = z_kind or S.AC.SCEN[scen][1]
        z = IS.noise(np.random.default_rng(np.random.SeedSequence([*(z_seed or S.AC.SEEDS[name]), r])), N, kind)
        g = dict(F=np.full(N, 2.0), z=z, iters=3)
        g["Y"] = g["F"] * z
        worlds.append(g)
        return g
    ctl = dict(kind=None, seed=None)
    monkeypatch.setattr(S.AC, "world_rep", lambda scen, name, r: world(scen, name, r, ctl["kind"], ctl["seed"]))
    monkeypatch.setattr(S.AC, "ctx", lambda kd, lv, g: seen.append((kd, lv, g)) or (kd, lv))
    monkeypatch.setattr(S.AR, "walk2", lambda c: tables(N))
    monkeypatch.setattr(S.ATN, "n1_check", lambda o, n: ([], 4, 2, 1))
    monkeypatch.setattr(S.AC, "e_of", lambda fs, f: float(np.mean(f) / np.mean(fs)))
    monkeypatch.setattr(S.AC, "CALLS", [])
    return dict(S=S, seen=seen, worlds=worlds, ctl=ctl, mp=monkeypatch)


@pytest.mark.parametrize("scen", ["mem", "int", "null", "rob", "weak"])
def test_one_runs_exactly_the_declared_series_on_one_world(stub, scen):
    S = stub["S"]
    stub["S"].AC.CALLS.append(("valid", 0, "cal"))
    o = S.one((scen, 0))
    want = sorted((kd, lv) for lv, ks in S.LV[scen].items() for kd in ks)
    assert sorted((k, lv) for k, lv, _ in stub["seen"]) == want and len(stub["worlds"]) == 1 and all(g is stub["worlds"][0] for _, _, g in stub["seen"])
    assert o["bad"] == [] and o["bad_calls"] == 0 and (o["scen"], o["r"]) == (scen, 0)
    f = o["f"]
    assert all("e.%s.%s.%s" % (lv, kd, p) in f and "q.%s.%s.%s" % (lv, kd, p) in f and "efr.%s.%s.%s" % (lv, kd, p) in f for kd, lv in want for p in ("old", "new"))
    assert f["n1m"] == 4.0 * len(want) and f["e.B.AM.new"] == pytest.approx(1.1) and f["e.B.AM.old"] == pytest.approx(1.0) and f["efr.B.AM.new"] == pytest.approx(1.5)
    if scen == "weak":
        assert {lv for _, lv, _ in stub["seen"]} == {"A", "B"} and {k for k, _, _ in stub["seen"]} == {"AM", "AMT"}         # S-weak′: AM, AMT на обоих уровнях
    if scen == "null":
        assert {lv for _, lv, _ in stub["seen"]} == {"B"} and "AMP" in {k for k, _, _ in stub["seen"]}


def test_weak_uses_cal_noise_same_as_mem_int_null_and_rob_uses_stress(stub):
    S = stub["S"]
    assert [S.AC.SCEN[s][1] for s in ("mem", "int", "null", "weak", "rob")] == ["cal", "cal", "cal", "cal", "stress"]
    assert list(inspect.signature(S.AC.z_of).parameters) == ["name", "r", "kind"]                    # Z не зависит от сценария (AC-M27)
    z = {s: S.AC.z_of("tune", 1, S.AC.SCEN[s][1]) for s in ("mem", "int", "null", "weak")}
    assert all(np.array_equal(z["weak"], z[s]) for s in z)
    assert not np.array_equal(z["weak"], S.AC.z_of("tune", 1, "stress"))


@pytest.mark.parametrize("scen,kind,seed", [("weak", "stress", None), ("weak", None, (20261114, 271, 1)), ("mem", "stress", None), ("int", None, (20261114, 270, 2))])
def test_world_with_foreign_Z_is_reported_AC_M21_AC_M27(stub, scen, kind, seed):
    stub["ctl"].update(kind=kind, seed=seed)                                                          # истина построена на другом Z, чем ряд (вид шума или сид)
    o = stub["S"].one((scen, 2))
    assert any("AC-M21" in b for b in o["bad"])


def test_world_Y_not_equal_F_times_Z_is_reported(stub, monkeypatch):
    S = stub["S"]
    real = S.AC.world_rep
    monkeypatch.setattr(S.AC, "world_rep", lambda scen, name, r: dict(real(scen, name, r), Y=np.ones(S.AC.N)))
    assert any("AC-M21" in b for b in S.one(("mem", 0))["bad"])


def test_calls_outside_the_named_set_are_counted_and_leak_is_visible(stub):
    S = stub["S"]
    S.AC.CALLS.extend([("valid", 0, "cal"), ("tune", 0, "cal"), ("tune", 1, "cal")])
    assert S.one(("mem", 0))["bad_calls"] == 2                    # name = valid: чужие — настроечные; в боевом прогоне пул не должен читать настроечный набор
    S.AC.CALLS.clear()
    S.AC.CALLS.append(("valid", 0, "cal"))
    assert S.one(("mem", 0), "valid")["bad_calls"] == 0
    assert S.AC.SEEDS["valid"] == (20261114, 271, 2) and S.AC.SEEDS["tune"] == (20261114, 271, 1) and S.SEED == S.AC.SEEDS["valid"]
    assert {268, 269, 270}.isdisjoint({S.SEED[1]})                # AC-M6: серии 268–270 не используются


def test_N1_problem_is_reported_with_series_name(stub, monkeypatch):
    S = stub["S"]
    monkeypatch.setattr(S.ATN, "n1_check", lambda o, n: (["вне ничьих"], 4, 2, 1))
    o = S.one(("int", 3))
    assert o["bad"] and all("Н.1" in b and "r=3" in b for b in o["bad"]) and len(o["bad"]) == sum(len(v) for v in S.LV["int"].values())
