"""UE, Т-В, `due_eval.registered / load / compute` (STAT_PLAN разд. 4, 9, 10): N — только из `S.UE.registered` (не число строк № 103, не максимум по ключам № 178, не ключ RG 1098 и DR 1091),
ключ `S.UE.eval` обязателен до таблиц с p (№ 123), sha рядов и кода сверяются, отказы. `load` — на подменённых загрузчиках (`monkeypatch`) и файлах синтетического корня; боевые файлы не читаются."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_due_eval_helpers import IDS, N_UE, ROOT, make_L, make_root, mutant, synth, tol  # noqa: E402
from s18_due_helpers import guard_snapshot  # noqa: E402
from models_v2.s18 import due_eval as EV  # noqa: E402
from models_v2.s18 import due_eval_t as T  # noqa: E402
from models_v2.s18 import w1_eval_cfg as C  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
GOOD = dict(n_base=1098, n=1101, n_wide_base=3953, n_wide=3959, rows=3, ids=list(IDS))


@pytest.fixture(scope="module", autouse=True)
def guard_real():
    """Боевые CHECKPOINT / ALL_TRIALS / ряды / документы UE — те же до и после (сверка снимком, № 204 г)."""
    before = guard_snapshot()
    yield
    assert guard_snapshot() == before


@pytest.fixture(autouse=True)
def _tol():
    with tol():
        yield


def raises(f) -> bool:
    try:
        f()
    except SystemExit:
        return True
    return False


def expect_refusal(f, what: str = "") -> None:
    """Отказ — только SystemExit; иное исключение или успех — AssertionError (мутант, падающий не отказом, тест ловит)."""
    try:
        f()
    except SystemExit:
        return
    except Exception as e:                                                                           # noqa: BLE001
        raise AssertionError("не отказ, а %s: %s" % (type(e).__name__, what)) from e
    raise AssertionError("не отказано: %s" % what)


def test_registered_good_and_refusals():
    assert EV.registered({"S.UE.registered": GOOD}) == GOOD
    for bad in (None, dict(GOOD, n=1098), dict(GOOD, n=1091), dict(GOOD, ids=["UE-x", "UE-c"]), dict(GOOD, ids=["UE-x", "UE-c", "RG-e"]), dict(GOOD, rows=2, n=1100), dict(GOOD, n_wide=3955), dict(GOOD, n="1101")):
        assert raises(lambda: EV.registered({} if bad is None else {"S.UE.registered": bad})), bad
    assert raises(lambda: EV.registered({"S.RG.registered": dict(GOOD, n=1098, ids=["RG-e", "RG-r", "RG-s"])}))     # ключ RG вместо ключа UE


@pytest.mark.parametrize("old,new", [("if k[\"n\"] != k[\"n_base\"] + k[\"rows\"] or k[\"n_wide\"] < k[\"n_wide_base\"] + 2 * k[\"rows\"]:", "if False:"),
                                     ("if sorted(k[\"ids\"]) != sorted(IDS) or k[\"rows\"] != len(IDS):", "if False:"), ("cp.get(KEY_REG)", "cp.get(\"S.RG.registered\")")])
def test_registered_mutants_caught(old, new):
    def reg_ok(mod):
        assert mod.registered({"S.UE.registered": GOOD, "S.RG.registered": dict(GOOD, n=1098, ids=["RG-e", "RG-r", "RG-s"])}) == GOOD     # ловушка: рядом ключ RG
        for c in ({"S.UE.registered": dict(GOOD, n=1098)}, {"S.UE.registered": dict(GOOD, ids=["UE-x", "UE-c", "RG-e"])}, {"S.RG.registered": GOOD}):
            expect_refusal(lambda c=c: mod.registered(c), str(c))
    reg_ok(EV)
    with pytest.raises((AssertionError, SystemExit)):
        reg_ok(mutant("due_eval", [(old, new)], tag=new))


# ---------- load на подменённых загрузчиках ----------

def fake_env(mod, mp, ps, s=None):
    s = s or synth()
    D = dict(s["D"], shas={"rck": "0" * 64})
    mp.setattr(mod.UR, "require", lambda p: None)
    mp.setattr(mod.UR, "load", lambda p: D)
    inp = dict(rv=D["rv"], tp=D["tp"], F=dict(s["K"], **{T.W9: D["W9"], T.DRE: D["DRe"]}), inputs={"x": "y"}, N=1091)
    mp.setattr(mod.E, "load", lambda x, p: inp)
    for i in IDS:
        s["fr"][i].to_parquet(ps.series[i])
    ps.inp["RGe"].parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(label=s["lab"])).to_parquet(ps.inp["RGe"])
    od = ps.doc / "or_fake.csv"
    od.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(border=["OR-c"] * 22 + ["OR-i"], t_plus=list(s["or_days"]) + [s["tp"][0]])).to_csv(od, index=False)
    mp.setattr(mod, "_ref", lambda p, k: od)
    mp.setattr(mod, "_z1", lambda p, d: s["z1"])
    return s


def test_load_takes_N_from_own_key_only(tmp_path, monkeypatch):
    ps = make_root(tmp_path / "r")
    s = fake_env(EV, monkeypatch, ps)
    cp = json.loads(ps.ckpt.read_text(encoding="utf-8"))
    assert cp["S.RG.registered"]["n"] == 1098 and cp["S.W15.DR.registered"]["n"] == 1091 and cp["S.ZZ_T.registered"]["n"] == 7000       # ловушки в корне
    L = EV.load(ps)
    assert L["N"] == N_UE == L["reg"]["n"] and L["real"] is True and len(L["or_days"]) == 22 and (L["lab"] == s["lab"]).all()
    assert L["shas"] == {i: C.sha(ps.series[i]) for i in IDS}


@pytest.mark.parametrize("new", ["len(IDS)", "max(v[\"n\"] for k, v in cp.items() if k.endswith(\".registered\"))", "inp[\"N\"]", "cp[\"S.RG.registered\"][\"n\"]"])
def test_load_N_source_mutants_caught(tmp_path, monkeypatch, new):
    ps = make_root(tmp_path / "r")
    mt = mutant("due_eval", [("N=reg[\"n\"]", "N=" + new)], tag=new)
    fake_env(mt, monkeypatch, ps)
    assert mt.load(ps)["N"] != N_UE                                                                  # мутант даёт иное N → проверка N == 1101 выше его ловит


@pytest.mark.parametrize("what", ["no_series", "or21", "rv_mismatch"])
def test_load_refusals(tmp_path, monkeypatch, what):
    ps = make_root(tmp_path / "r")
    s = fake_env(EV, monkeypatch, ps)
    if what == "no_series":
        ps.series["UE-k"].unlink()
    elif what == "or21":
        od = ps.doc / "or_fake.csv"
        pd.DataFrame(dict(border=["OR-c"] * 21, t_plus=list(s["or_days"])[:21])).to_csv(od, index=False)
    else:
        bad = dict(s["D"], shas={}, rv=s["D"]["rv"] * (1 + 1e-12))
        monkeypatch.setattr(EV.UR, "load", lambda p: bad)
    assert raises(lambda: EV.load(ps))


# ---------- compute: ключ S.UE.eval, sha, допуск, сверки ----------

def put_cp(ps, cp):
    ps.ckpt.write_text(json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def test_compute_known_N_and_head(tmp_path):
    ps = make_root(tmp_path / "r")
    res = EV.compute(ps, make_L())
    assert res["N"] == N_UE and (res["main"]["n_holm"] == N_UE).all() and res["key"]["written_at"] and res["admit"]["admitted"] is True
    h = EV.head("UE_MAIN.csv", "ue-main-1", res)
    assert "N программы %d из ключа S.UE.registered" % N_UE in h and "статус: разведочный пилот" in h and "# код sha256:" in h and "ряды UE:" in h


HOWS = ["no_key", "series_sha", "code_name_sha", "passport", "no_admit", "series_tampered", "day_absent"]


def corrupt(how, ps, L):
    if how == "no_key":
        del L["cp"]["S.UE.eval"]                                                                     # таблицы с p без ключа — отказ (№ 123)
    elif how == "series_sha":
        L["cp"]["S.UE.eval"]["series_sha256"] = dict(L["shas"], **{"UE-k": "0" * 64})
    elif how == "code_name_sha":
        L["cp"]["S.UE.eval"]["code_sha256"] = {"due_doc.py": "0" * 64}
    elif how == "passport":
        ps.passport.write_text(json.dumps({"sha256": {"series": dict(L["shas"], **{"UE-x": "1" * 64})}}), encoding="utf-8")
    elif how == "no_admit":
        ps.admit.unlink()
    elif how == "series_tampered":
        f = L["fr"]["UE-x"].copy()
        i = int(np.flatnonzero(np.isfinite(f["den"].to_numpy(float)))[5])
        f.loc[f.index[i], "den"] *= 1.0000001                                                        # знаменатель x ≠ пересчёту (дальше не используется — единственный сторож series_bad)
        L["fr"] = dict(L["fr"], **{"UE-x": f})
    else:
        L["tp"] = pd.DatetimeIndex(L["tp"]) + pd.Timedelta(days=1)                                   # 24.02.2022 нет среди t⁺


@pytest.mark.parametrize("how", HOWS)
def test_compute_refusals(tmp_path, how):
    ps, L = make_root(tmp_path / "r"), make_L()
    corrupt(how, ps, L)
    expect_refusal(lambda: EV.compute(ps, L), how)


def test_compute_accepts_real_code_sha_in_key(tmp_path):
    ps = make_root(tmp_path / "r")
    L = make_L()
    L["cp"]["S.UE.eval"]["code_sha256"] = EV._sha_code()
    assert EV.compute(ps, L)["N"] == N_UE


GUARD = [("no_key", "    if not isinstance(ek, dict):\n        raise SystemExit(", "    if False:\n        raise SystemExit("), ("series_sha", "    if ek.get(\"series_sha256\") != L[\"shas\"]:", "    if False:"),
         ("code_name_sha", "    if bad:\n        raise SystemExit(\"sha кода", "    if False:\n        raise SystemExit(\"sha кода"), ("no_admit", "    if not ps.admit.exists():", "    if False:"),
         ("passport", "if ps.passport.exists() and json", "if False and json"), ("series_tampered", "bad = UR.series_bad(fr, L) + (UR.real_bad(fr) if L.get(\"real\") else [])", "bad = []")]


@pytest.mark.parametrize("how,old,new", GUARD, ids=[g[0] for g in GUARD])
def test_compute_guard_mutants_caught(tmp_path, how, old, new):
    ps, L = make_root(tmp_path / "r"), make_L()
    corrupt(how, ps, L)
    expect_refusal(lambda: EV.compute(ps, L), how)                                                   # настоящий код отказывает
    with pytest.raises(AssertionError):
        expect_refusal(lambda: mutant("due_eval", [(old, new)], tag=how).compute(ps, L), how)        # мутант — нет
