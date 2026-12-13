"""Р2-TST, T3c3: регистрация до счёта (`fit.run_series`, `run.check_reg`), dev строго t⁺ ≤ 31.12.2021, F3 = геометрическое среднее зёрен.

Синтетика в tmp; реальные ряды `data/regen/gl3v/T3/T3c3.*` и реестр — только чтение. Мутанты — копии `fit.py` / `run.py` в scratchpad.
"""
import json
import os
import shutil
import time
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import evalq, reestr, wf
from models_v2.gl3v.t3 import c2core
from tests.gl3v_t3_helpers import patch_params, reg_shim, world
from tests.test_gl3v_t3c3_helpers import caught, mutant, real

FIT, RUN = real("fit"), real("run")
SEEDS, REAL_OUT = FIT.SEEDS, FIT.OUT
GUARD = 'if not reg or reg[0]["params_sha"] != key_of(kind, scope) or reg[0]["code_sha"] not in CODE_REG:'


def _fails(check, *a, **k) -> bool:
    """Мутант пойман, если проверка упала любым исключением (сбой самого мутанта — тоже поимка)."""
    try:
        check(*a, **k)
    except Exception:  # noqa: BLE001
        return True
    return False


# ---------- регистрация до счёта: run_series ----------
class Bomb(RuntimeError):
    pass


def _arm(mod, mp, tmp, rows):
    """Подмена в модуле mod (копия или боевой): ряды в tmp, реестр = rows, ключ — строка, matrix2 — бомба (расчёт начат)."""
    calls = []
    mp.setattr(mod, "OUT", tmp)
    mp.setattr(mod, "reestr", SimpleNamespace(read=lambda: list(rows)))
    mp.setattr(mod, "key_of", lambda kind, scope: f"KEY-{kind}-{scope}")
    mp.setattr(mod.c2core, "matrix2", lambda *a, **k: (calls.append(a), (_ for _ in ()).throw(Bomb("расчёт начат")))[1])
    return calls


def _reg(mod, i="T3c3.NOES", key="KEY-NOES-dev", code=None, h="22", kind="reg"):
    return {"kind": kind, "id": i, "h": h, "params_sha": key, "code_sha": mod.CODE if code is None else code}


def _refusals(mod, mp, tmp):
    """Расчёт не начинается (SystemExit до matrix2, ни одного файла) без регистрации, с чужим ключом, чужим кодом, чужим id/h, строкой res."""
    bad = [("пусто", []), ("ключ", [_reg(mod, key="OTHER")]), ("код", [_reg(mod, code="0" * 64)]), ("id", [_reg(mod, i="T3c3.F3")]),
           ("h", [_reg(mod, h="5")]), ("res вместо reg", [_reg(mod, kind="res")])]
    for name, rows in bad:
        calls = _arm(mod, mp, tmp, rows)
        try:
            mod.run_series("T3c3.NOES", "NOES", "dev", 42)
        except SystemExit:
            pass
        except Bomb:
            raise AssertionError(f"{name}: расчёт начат без действующей регистрации")
        else:
            raise AssertionError(f"{name}: нет отказа")
        assert not calls and not list(tmp.iterdir()), f"{name}: расчёт или запись до отказа"
    calls = _arm(mod, mp, tmp, [_reg(mod)])  # честная регистрация: проверка пройдена, расчёт начат (бомба)
    with pytest.raises(Bomb):
        mod.run_series("T3c3.NOES", "NOES", "dev", 42)
    assert len(calls) == 1


def test_run_series_refuses_before_any_computation_or_write(monkeypatch, tmp_path):
    _refusals(FIT, monkeypatch, tmp_path)


@pytest.mark.parametrize("tag,new", [
    ("guard_off", "if False:"),
    ("key_ignored", 'if not reg or reg[0]["code_sha"] not in CODE_REG:'),
    ("code_ignored", 'if not reg or reg[0]["params_sha"] != key_of(kind, scope):'),
    ("unregistered_passes", 'if reg and (reg[0]["params_sha"] != key_of(kind, scope) or reg[0]["code_sha"] not in CODE_REG):'),
])
def test_mutation_registration_guard_caught(monkeypatch, tmp_path, tag, new):
    assert _fails(_refusals, mutant("fit", (GUARD, new), tag=tag), monkeypatch, tmp_path)


def test_existing_series_is_not_overwritten(monkeypatch, tmp_path):
    (tmp_path / "T3c3.NOES.h22.s42.parquet").write_bytes(b"x")
    calls = _arm(FIT, monkeypatch, tmp_path, [_reg(FIT)])
    with pytest.raises(FileExistsError):
        FIT.run_series("T3c3.NOES", "NOES", "dev", 42)
    assert not calls and (tmp_path / "T3c3.NOES.h22.s42.parquet").read_bytes() == b"x"


def _check_reg_env(mod, mp, tmp, reg_time, file_time):
    p = tmp / "T3c3.NOES.h22.s42.parquet"
    p.write_bytes(b"x")
    os.utime(p, (file_time, file_time))
    rows = [] if reg_time is None else [{"kind": "reg", "id": "T3c3.NOES", "h": "22", "time": datetime.fromtimestamp(reg_time).isoformat(timespec="seconds")}]
    mp.setattr(FIT, "OUT", tmp)
    mp.setattr(mod.reestr, "read", lambda: rows)


def _check_reg_cases(mod, mp, tmp):
    t = time.time() - 1000
    _check_reg_env(mod, mp, tmp, t - 100, t)
    assert mod.check_reg() == 0, "ряд записан после регистрации — это норма"
    _check_reg_env(mod, mp, tmp, t + 100, t)
    assert mod.check_reg() == 1, "ряд старше регистрации — должно быть отказом"
    _check_reg_env(mod, mp, tmp, None, t)
    assert mod.check_reg() == 1, "ряд без регистрации — должно быть отказом"


def test_check_reg_known_answer(monkeypatch, tmp_path):
    _check_reg_cases(RUN, monkeypatch, tmp_path)


@pytest.mark.parametrize("tag,old,new", [
    ("later_ok", 'p.stat().st_mtime < datetime', 'p.stat().st_mtime > datetime'),
    ("unregistered_ok", "if r is None or p.stat()", "if r is not None and p.stat()"),
])
def test_mutation_check_reg_caught(monkeypatch, tmp_path, tag, old, new):
    assert _fails(_check_reg_cases, mutant("run", (old, new), tag=tag), monkeypatch, tmp_path)


def test_real_series_registered_before_calculation_and_full_after_dev_result():
    rows = [r for r in reestr.read() if r["id"].startswith("T3c3.") and r["h"] == "22"]
    reg = {r["id"]: datetime.fromisoformat(r["time"]).timestamp() for r in rows if r["kind"] == "reg"}
    res = {r["id"]: datetime.fromisoformat(r["time"]).timestamp() for r in rows if r["kind"] == "res"}
    assert {"T3c3.CARD", "T3c3.NOES", "T3c3.F3", "T3c3.NOES.full", "T3c3.F3.full", "T3c3.F2base.full", "T3c3.F2av.full"} <= set(reg)
    files = sorted(FIT.OUT.glob("T3c3.*.h22.s*.parquet"))
    assert len(files) >= 3 + 1 + 3 + 3 + 1 + 1  # NOES, F3, NOES.full, F2base.full, F3.full, F2av.full
    for p in files:
        i = p.name.split(".h22.")[0]
        assert reg[i] <= p.stat().st_mtime + 1, f"{p.name}: ряд записан раньше регистрации"
        assert i in res and res[i] >= reg[i], f"{i}: нет результата после регистрации"
    assert reg["T3c3.CARD"] <= reg["T3c3.NOES"] and min(reg[i] for i in reg if i.endswith(".full")) >= res["T3c3.F3"], "full зарегистрирован раньше результата dev"
    assert RUN.main(["--check-reg"]) == 0


# ---------- dev строго t⁺ ≤ 31.12.2021 ----------
@pytest.fixture(scope="module")
def dev_world():
    pr, X, y, cols = world(h=22, seed=5, signal=1.0, start="2011-01-03", end="2021-12-31")
    return pr, X, y, np.zeros(len(pr)), np.ones(len(pr), bool), cols


def _dev_run(mod, mp, tmp, dev_world):
    patch_params(mp, n=20)
    spec = FIT.noes_spec()
    mp.setattr(mod, "OUT", tmp)
    mp.setattr(mod, "reestr", SimpleNamespace(read=lambda: [_reg(mod, key="K")]))
    mp.setattr(mod, "key_of", lambda kind, scope: "K")
    mp.setattr(mod, "noes_spec", lambda: spec)
    mp.setattr(mod.c2core, "matrix2", lambda *a, **k: dev_world)
    mod.run_series("T3c3.NOES", "NOES", "dev", 42)
    f = pd.read_parquet(tmp / "T3c3.NOES.h22.s42.parquet")
    meta = json.loads((tmp / "T3c3.NOES.h22.s42.json").read_text())
    return f, meta


def _dev_checks(mod, mp, tmp, dev_world):
    f, meta = _dev_run(mod, mp, tmp, dev_world)
    pr = dev_world[0]
    assert sorted(f["date"].dt.year.unique()) == list(range(2017, 2022)) and meta["scope"] == "dev"
    tp = f.merge(pr[["date", "ticker", "tp"]], on=["date", "ticker"], how="left")["tp"]
    assert tp.notna().all() and tp.max() <= pd.Timestamp("2021-12-31") and f["date"].max() <= pd.Timestamp("2021-12-31")
    assert [s["year"] for s in meta["steps"]] == list(range(2017, 2022))
    assert all(s["max_tp_fit"] <= f"{s['year'] - 2}-12-31" for s in meta["steps"])


def test_dev_run_years_and_tplus_strict(monkeypatch, tmp_path, dev_world):
    assert list(wf.STEPS["dev"]) == list(range(2017, 2022))
    _dev_checks(FIT, monkeypatch, tmp_path, dev_world)


def test_mutation_dev_runs_full_steps_caught(monkeypatch, tmp_path, dev_world):
    mod = mutant("fit", ("years = wf.STEPS[scope]", 'years = wf.STEPS["full"]'), tag="steps_full")
    assert _fails(_dev_checks, mod, monkeypatch, tmp_path, dev_world)


def test_real_dev_series_strict_2021():
    pr = c2core.matrix2(22, "mix_med", "ln", "dev")[0]
    assert pr["tp"].max() <= pd.Timestamp("2021-12-31")
    for s in SEEDS:
        f = pd.read_parquet(FIT.OUT / f"T3c3.NOES.h22.s{s}.parquet")
        tp = f.merge(pr[["date", "ticker", "tp"]], on=["date", "ticker"], how="left")["tp"]
        assert len(f) and tp.notna().all() and tp.max() <= pd.Timestamp("2021-12-31")
        assert sorted(f["date"].dt.year.unique()) == list(range(2017, 2022))
        meta = json.loads((FIT.OUT / f"T3c3.NOES.h22.s{s}.json").read_text())
        assert meta["scope"] == "dev" and [m["year"] for m in meta["steps"]] == list(range(2017, 2022))
        assert all(m["max_tp_fit"] <= f"{m['year'] - 2}-12-31" for m in meta["steps"]), "блок Y−1 или позже в fit"


# ---------- проверка рядов `--check-dev/--check-full`: число деревьев ----------
def _copy_meta(tmp, scope):
    names = [f"T3c3.NOES.h22.s{s}.json" for s in SEEDS] + [f"T3c2.M1.h22.s{s}.json" for s in SEEDS] if scope == "dev" else \
        [f"T3c3.NOES.full.h22.s{s}.json" for s in SEEDS] + [f"T3c3.F2base.full.h22.s{s}.json" for s in SEEDS]
    for n in names:
        shutil.copy(REAL_OUT / n, tmp / n)


def _edit(tmp, name, fn):
    p = tmp / name
    m = json.loads(p.read_text())
    fn(m)
    p.write_text(json.dumps(m))


@pytest.mark.parametrize("scope", ["dev", "full"])
def test_check_series_known_answer_on_copy(monkeypatch, tmp_path, scope):
    monkeypatch.setattr(FIT, "OUT", tmp_path)
    _copy_meta(tmp_path, scope)
    assert RUN.check_series(scope) == 0
    pref = "T3c3.NOES.h22" if scope == "dev" else "T3c3.NOES.full.h22"
    n_json = FIT.noes_spec()["ntrees"][0]
    for what, fn in (("0 деревьев", lambda m: m["steps"][1].update(n_trees=0)), ("n_json + 1", lambda m: m["steps"][2].update(n_trees=n_json + 1)),
                     ("n_max ≠ n_json", lambda m: m["steps"][0].update(n_max=n_json - 1))):
        _copy_meta(tmp_path, scope)
        _edit(tmp_path, f"{pref}.s43.json", fn)
        assert RUN.check_series(scope) == 1, f"{what}: проверка не покраснела"


def _tree_bound_cases(mod, mp, tmp, scope):
    mp.setattr(FIT, "OUT", tmp)
    n_json = FIT.noes_spec()["ntrees"][0]
    for fn in (lambda m: m["steps"][1].update(n_trees=0), lambda m: m["steps"][2].update(n_trees=n_json + 1)):
        _copy_meta(tmp, scope)
        _edit(tmp, f"T3c3.NOES.h22.s43.json", fn)
        assert mod.check_series(scope) == 1, "граница числа деревьев не проверяется"


@pytest.mark.parametrize("tag,old,new", [
    ("lower_zero", '1 <= a["n_trees"] <= n_json == a["n_max"] and a["n_fit"]', '0 <= a["n_trees"] <= n_json == a["n_max"] and a["n_fit"]'),
    ("upper_plus", '1 <= a["n_trees"] <= n_json == a["n_max"] and a["n_fit"]', '1 <= a["n_trees"] <= n_json + 5 and a["n_fit"]'),
])
def test_mutation_check_series_tree_bound_caught(monkeypatch, tmp_path, tag, old, new):
    assert caught(_tree_bound_cases, mutant("run", (old, new), tag=tag), monkeypatch, tmp_path, "dev")
    _tree_bound_cases(RUN, monkeypatch, tmp_path, "dev")


def test_real_checks_dev_full_green_and_unknown_command_refused_without_write(monkeypatch, tmp_path):
    assert RUN.main(["--check-dev"]) == 0 and RUN.main(["--check-full"]) == 0
    monkeypatch.setattr(FIT, "register", lambda *a: (_ for _ in ()).throw(AssertionError("register вызван")))
    monkeypatch.setattr(FIT, "run_series", lambda *a: (_ for _ in ()).throw(AssertionError("расчёт начат")))
    monkeypatch.setattr(FIT, "finish", lambda *a: (_ for _ in ()).throw(AssertionError("finish вызван")))
    for argv in (["--chek-reg"], ["register"], ["register", "dev", "x"], ["compute", "dev", "99"], ["compute", "dev"], ["compute", "test", "42"], ["finish", "dev", "1"], []):
        assert RUN.main(argv) == 2, argv


# ---------- F3 = геометрическое среднее зёрен ----------
K = {42: 0.5, 43: 1.0, 44: 2.0}  # геом. среднее множителей = 1; арифметическое = 7/6


def _seed_frames(tmp):
    d = pd.bdate_range("2017-01-02", "2021-12-31")
    base = pd.DataFrame({"date": np.repeat(d, 2), "ticker": np.tile(["AAA", "BBB"], len(d))})
    base["rv"] = 1e-4 * (1 + 0.5 * np.sin(np.arange(len(base))))
    for s, k in K.items():
        base.assign(f=base["rv"] * k).to_parquet(tmp / f"T3c3.NOES.h22.s{s}.parquet")
    return base


def _f3_env(mod, mp, tmp):
    base = _seed_frames(tmp)
    shim, reg = reg_shim(tmp)
    mp.setattr(mod, "OUT", tmp)
    mp.setattr(mod, "reestr", shim)
    mp.setattr(mod, "key_of", lambda kind, scope: f"K-{kind}-{scope}")
    mp.setattr(mod, "CARD", tmp / "CARD.md")
    (tmp / "CARD.md").write_text("карточка")
    mod.register("dev")
    return base, shim


def _f3_known(mod, mp, tmp):
    base, shim = _f3_env(mod, mp, tmp)
    mod.finish("dev")
    f3 = pd.read_parquet(tmp / "T3c3.F3.h22.s0.parquet")
    assert np.allclose(f3["f"], base["rv"], rtol=1e-12, atol=0), "F3 ≠ exp(среднее ln f) трёх зёрен"
    assert len(f3) == len(base) and (f3["date"].to_numpy() == base["date"].to_numpy()).all()
    res = {r["id"]: float(r["qlike_dev"]) for r in shim.read() if r["kind"] == "res"}
    f3_d1 = float(evalq.d1(evalq.align({"x": f3}), ["x"], years=range(2017, 2022))["x"])
    assert res["T3c3.F3"] == pytest.approx(f3_d1, abs=1e-15) and set(res) == {"T3c3.NOES", "T3c3.F3"}
    assert abs(f3_d1) < 1e-12, "при f = rv потеря QLIKE = 0"


def test_f3_is_geometric_mean_of_seeds_known_answer(monkeypatch, tmp_path):
    _f3_known(FIT, monkeypatch, tmp_path)


def _arith(frames):
    out = frames[0][["date", "ticker", "rv"]].copy()
    out["f"] = np.mean([f["f"].to_numpy() for f in frames], axis=0)
    return out


@pytest.mark.parametrize("tag,old,new,bind", [
    ("arithmetic_mean", "c2final.geo(list(fr.values())).to_parquet(p)", "_arith(list(fr.values())).to_parquet(p)", {"_arith": _arith}),
    ("two_seeds_only", "c2final.geo(list(fr.values())).to_parquet(p)", "c2final.geo(list(fr.values())[:2]).to_parquet(p)", {}),
])
def test_mutation_f3_not_geometric_mean_of_three_caught(monkeypatch, tmp_path, tag, old, new, bind):
    assert caught(_f3_known, mutant("fit", (old, new), tag=tag, bind=bind), monkeypatch, tmp_path)


def test_real_f3_equals_geometric_mean_of_seeds_not_arithmetic():
    pairs = [("T3c3.NOES", "T3c3.F3"), ("T3c3.NOES.full", "T3c3.F3.full"), ("T3c3.F2base.full", "T3c3.F2av.full")]
    for src, av in pairs:
        fr = [pd.read_parquet(FIT.OUT / f"{src}.h22.s{s}.parquet") for s in SEEDS]
        F = pd.read_parquet(FIT.OUT / f"{av}.h22.s0.parquet")
        keys = lambda d: list(zip(d["date"], d["ticker"]))  # noqa: E731
        assert all(keys(f) == keys(fr[0]) for f in fr) and keys(F) == keys(fr[0]), f"{av}: ключи/порядок не как у первого зерна"
        lf = np.mean([np.log(f["f"].to_numpy()) for f in fr], axis=0)
        assert np.allclose(F["f"].to_numpy(), np.exp(lf), rtol=1e-12, atol=0), f"{av} ≠ exp(среднее ln f) зёрен {src}"
        assert np.array_equal(F["rv"].to_numpy(), fr[0]["rv"].to_numpy())
        arith = np.mean([f["f"].to_numpy() for f in fr], axis=0)
        assert np.abs(F["f"].to_numpy() / arith - 1).max() > 1e-4, f"{av}: тест нечувствителен — среднее геометрическое неотличимо от арифметического"
