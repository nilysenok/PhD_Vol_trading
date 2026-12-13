"""Р2-TST2, T2c3 (ансамбль зёрен XGBoost h = 1): ветка «full не считается при отклонении», геометрическое среднее, регистрация до счёта.

Синтетика в tmp: `store.path/meta_path` и реестр подменяются; боевые ряды `T2-C3-*` и реестр не читаются и не пишутся.
Мутанты — копии модулей `models_v2/gl3v/t2c3/` в scratchpad (импорты настоящие), подмены не остаются в процессе.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t2 import rule, store
from models_v2.gl3v.t2c3 import decide, fit

SRC = Path(fit.__file__).parent
MUT_DIR = Path(os.environ.get(
    "GL3V_R2T2_MUT_DIR",
    "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/R2T2"))
SEEDS = fit.SEEDS


def mutant(name: str, *repl: tuple, tag: str):
    src = (SRC / f"{name}.py").read_text(encoding="utf-8")
    for old, new in repl:
        assert src.count(old) == 1, f"мутант {tag}: фрагмент встретился {src.count(old)} раз: {old!r}"
        src = src.replace(old, new)
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"\W", "_", tag)
    path = MUT_DIR / f"t2c3_{name}__{safe}.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"r2t2_t2c3_{name}_{safe}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def drop_mutants():
    yield
    for k in [k for k in sys.modules if k.startswith("r2t2_t2c3_")]:
        del sys.modules[k]


def caught(check, *a, **k) -> bool:
    try:
        check(*a, **k)
    except (AssertionError, SystemExit):   # SystemExit — отказ самого кода (мутант сломал расчёт) тоже поимка
        return True
    return False


def seed_frame(seed: int, n: int = 120, spread: float = 0.15, years=(2017, 2018, 2019, 2020, 2021), shuffle: bool = False) -> pd.DataFrame:
    """Ряд зерна как в store.load: date, ticker, rv, f (float32), step, trees. Общие ключи и цель у зёрен, прогнозы — шум вокруг цели."""
    rng0, rng = np.random.default_rng(1), np.random.default_rng(seed)
    parts = []
    for t in ("AAA", "BBB"):
        d = pd.bdate_range(f"{years[0]}-01-03", f"{years[-1]}-12-31")[::max(1, 260 // n)]   # n дат в год
        rv = np.exp(rng0.normal(-8, 0.4, len(d)))
        parts.append(pd.DataFrame({"date": d, "ticker": t, "rv": rv, "f": (rv * np.exp(spread * rng.normal(size=len(d)))).astype("float32"),
                                   "step": d.year, "trees": 10 + seed % 7 + np.arange(len(d)) % 3}))
    out = pd.concat(parts, ignore_index=True)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True) if shuffle else out


# ---------------- ансамбль = геометрическое среднее зёрен ----------------
def check_geo(mod):
    fr = {s: seed_frame(s, shuffle=(s == 43)) for s in SEEDS}
    out = mod.geo(fr)
    key = lambda d: d.sort_values(["date", "ticker"]).reset_index(drop=True)  # noqa: E731
    ds = [key(d) for d in fr.values()]
    want = np.exp(np.mean([np.log(d["f"].to_numpy(dtype="float64")) for d in ds], axis=0))
    assert np.array_equal(out["F"].to_numpy(), want), "F ≠ exp(среднее ln F зёрен) побитно (float64, ключи выровнены по (date, ticker))"
    arith = np.mean([d["f"].to_numpy(dtype="float64") for d in ds], axis=0)
    assert np.abs(out["F"].to_numpy() / arith - 1).max() > 1e-4, "на синтетике геометрическое среднее ≈ арифметическому: проверка слепа"
    assert np.array_equal(out["trees"].to_numpy(), np.min([d["trees"].to_numpy() for d in ds], axis=0)), "число деревьев — минимум по зёрнам"
    assert out[["date", "ticker", "step"]].equals(ds[0][["date", "ticker", "step"]]) and np.array_equal(out["y"].to_numpy(), ds[0]["rv"].to_numpy())
    assert (out["seed"] == 0).all() and list(out.columns) == ["date", "ticker", "step", "y", "F", "trees", "seed"]


def test_geo_is_geometric_mean_known_answer():
    check_geo(fit)
    f = {s: pd.DataFrame({"date": pd.to_datetime(["2018-01-02"]), "ticker": "A", "rv": 1.0, "f": np.float32(v), "step": 2018, "trees": 5})
         for s, v in zip(SEEDS, (1.0, 4.0, 16.0))}
    assert abs(float(fit.geo(f)["F"].iloc[0]) - 4.0) < 1e-12, "геометрическое среднее 1, 4, 16 = 4 (арифметическое было бы 7)"


GEO_LN = 'np.log(d["f"].to_numpy(dtype="float64")) for d in ds'
GEO_MUTANTS = {
    "arithmetic_mean": ('"F": np.exp(lf)', '"F": np.mean([d["f"].to_numpy(dtype="float64") for d in ds], axis=0)'),
    "median_of_seeds": ('"F": np.exp(lf)', '"F": np.median([d["f"].to_numpy(dtype="float64") for d in ds], axis=0)'),
    "ln_in_float32": (GEO_LN, GEO_LN.replace("float64", "float32")),
    "trees_max": ('np.min([d["trees"]', 'np.max([d["trees"]'),
    "keys_not_sorted": ('d.sort_values(["date", "ticker"]).reset_index(drop=True) for d in fr.values()', "d.reset_index(drop=True) for d in fr.values()"),
}


@pytest.mark.parametrize("tag", sorted(GEO_MUTANTS))
def test_geo_mutants_caught(tag):
    assert caught(check_geo, mutant("fit", GEO_MUTANTS[tag], tag="geo_" + tag)), tag


def check_geo_refusals(mod):
    fr = {s: seed_frame(s) for s in SEEDS}
    bad = {**fr, 44: fr[44].assign(ticker=fr[44]["ticker"].replace({"BBB": "CCC"}))}
    for label, frames in (("ключи", bad), ("цель", {**fr, 44: fr[44].assign(rv=fr[44]["rv"] * 1.001)})):
        try:
            mod.geo(frames)
        except SystemExit:
            continue
        raise AssertionError(f"ансамбль построен при несовпадающих {label} зёрен")


def test_geo_refuses_mismatching_keys_or_target():
    check_geo_refusals(fit)
    assert caught(check_geo_refusals, mutant("fit", ('raise SystemExit("ключи или цель зёрен не совпали")', "pass"), tag="geo_no_refusal"))


# ---------------- ветка «full не считается при отклонении» ----------------
class World:
    """Подмены: ряды и мета в tmp; реестр = список rows; register/record пишут туда же. decide.accepted управляется тестом."""

    def __init__(self, mp, tmp, accepted: bool, rows=()):
        self.tmp, self.rows, self.accepted, self.loaded = tmp, list(rows), accepted, []
        mp.setattr(store, "path", lambda i, h, s: tmp / f"{i}_h{h}_s{s}.parquet")
        mp.setattr(store, "meta_path", lambda i, h: tmp / f"{i}_h{h}_meta.json")
        mp.setattr(fit.reestr, "read", lambda *a, **k: list(self.rows))
        mp.setattr(fit.reestr, "register", self._register)
        mp.setattr(fit.reestr, "record", lambda i, q, h=None, **k: self.rows.append({"kind": "res", "id": i, "h": str(h), "q": q}))
        mp.setattr(decide, "accepted", lambda: self.accepted)
        mp.setattr(fit, "CARD", tmp / "C3_CARD.md")
        (tmp / "C3_CARD.md").write_text("карточка")

    def _register(self, id, team, cycle, scope, code_sha, params_sha, note="", *, h):
        self.rows.append({"kind": "reg", "id": id, "team": team, "cycle": cycle, "scope": scope, "code_sha": code_sha, "params_sha": params_sha, "h": str(h)})

    def write_seeds(self, base: str, **kw):
        for s in SEEDS:
            seed_frame(s, **kw).rename(columns={"rv": "y", "f": "F"}).to_parquet(store.path(base, fit.H, s))


def expect_full_gate(fn, mod_name="full не считается"):
    try:
        fn()
    except SystemExit as e:
        assert mod_name in str(e), f"остановка по другой причине: {e}"
        return
    raise AssertionError("ветка «full при отклонении» не остановила расчёт")


def check_full_gate(mod, mp, tmp):
    w = World(mp, tmp, accepted=False)
    w.write_seeds("T2-FULL")
    expect_full_gate(lambda: mod._gate("full"))
    expect_full_gate(lambda: mod.register("full"))
    expect_full_gate(lambda: mod.compute("full"))
    assert w.rows == [] and not list(tmp.glob("T2-C3-*")), "при отклонении записан ряд или строка реестра full"
    mod._gate("dev")                       # dev ступень решением не закрыта
    w.accepted = True
    mod._gate("full")                      # принята — full допустим


def test_full_not_computed_when_stage_rejected(monkeypatch, tmp_path):
    check_full_gate(fit, monkeypatch, tmp_path)


def test_gate_dev_never_asks_decision(monkeypatch, tmp_path):
    World(monkeypatch, tmp_path, accepted=False)
    monkeypatch.setattr(decide, "accepted", lambda: (_ for _ in ()).throw(AssertionError("dev спрашивает решение по full")))
    fit._gate("dev")


GATE_OLD = '    if scope == "full":\n        from models_v2.gl3v.t2c3 import decide\n        if not decide.accepted():'
GATE_MUTANTS = {
    "inverted": GATE_OLD.replace("if not decide.accepted():", "if decide.accepted():"),
    "dev_instead_of_full": GATE_OLD.replace('if scope == "full":', 'if scope == "dev":'),
    "never": GATE_OLD.replace("if not decide.accepted():", "if False:"),
}


@pytest.mark.parametrize("tag", sorted(GATE_MUTANTS))
def test_full_gate_mutants_caught(monkeypatch, tmp_path, tag):
    m = mutant("fit", (GATE_OLD, GATE_MUTANTS[tag]), tag="gate_" + tag)
    with monkeypatch.context() as mp:
        assert caught(check_full_gate, m, mp, tmp_path), tag


@pytest.mark.parametrize("tag,old,new", [
    ("register_without_gate", '    _gate(scope)\n    todo = [', "    todo = ["),
    ("compute_without_gate", "    _gate(scope)\n    pq = store.path", "    pq = store.path"),
])
def test_gate_removed_from_register_or_compute_caught(monkeypatch, tmp_path, tag, old, new):
    m = mutant("fit", (old, new), tag="gate_" + tag)
    with monkeypatch.context() as mp:
        assert caught(check_full_gate, m, mp, tmp_path), tag


def test_decision_conditions_a3_not_applicable_and_all_others_required():
    names = ("A1", "A2", "A3", "A4", "A5", "A6", "A7")
    ok = {"A": {k: True for k in names}}
    assert decide.verdict({"A": {**ok["A"], "A3": False}}) is True and decide.NA == ("A3",)
    assert "A3" not in decide.conditions(ok)
    for k in names:
        if k != "A3":
            assert decide.verdict({"A": {**ok["A"], k: False}}) is False, f"{k} не обязательно"


def check_decision(mod):
    names = ("A1", "A2", "A3", "A4", "A5", "A6", "A7")
    assert mod.verdict({"A": {k: (k != "A3") for k in names}}) is True and mod.verdict({"A": {k: (k != "A5") for k in names}}) is False
    assert mod.verdict({"A": {k: (k == "A1") for k in names}}) is False


@pytest.mark.parametrize("tag,old,new", [("a3_required", 'NA = ("A3",)', "NA = ()"), ("any_instead_of_all", "return all(conditions(m).values())", "return any(conditions(m).values())")])
def test_decision_mutants_caught(tag, old, new):
    assert caught(check_decision, mutant("decide", (old, new), tag="dec_" + tag))
    check_decision(decide)


def test_compare_called_with_h1_threshold_1pct_on_dev_and_ensemble_repeated_per_seed(monkeypatch):
    base = {s: seed_frame(s) for s in SEEDS}
    seen = []
    monkeypatch.setattr(decide.fit, "seed_frames", lambda scope: base)
    monkeypatch.setattr(store, "path", lambda i, h, s: Path(__file__))   # «ряд существует»
    monkeypatch.setattr(store, "load", lambda i, h, s: seen.append((i, h, s)) or base[42])
    monkeypatch.setattr(rule, "compare", lambda prev, new, h, thr: seen.append(("compare", h, thr, sorted(new))) or {"A": {}})
    decide.compare()
    assert ("compare", 1, 1.0, list(SEEDS)) in seen and ("T2-C3-ENS", 1, 0) in seen, seen
    m = mutant("decide", ("THR = 1.0", "THR = 0.5"), tag="thr_half")
    seen.clear()
    monkeypatch.setattr(m.rule, "compare", lambda prev, new, h, thr: seen.append(("compare", h, thr)) or {"A": {}})
    m.compare()
    assert ("compare", 1, 1.0) not in seen, "порог 0,5 % вместо 1,0 % не отличим"


# ---------------- регистрация до расчёта ----------------
def full_flow(mod, mp, tmp, scope="dev", registered: str | None = "yes"):
    """Мир с зёрнами; register → compute. registered: yes | no | other_key | other_code. Возвращает World."""
    w = World(mp, tmp, accepted=True)
    base = fit.BASE[scope]
    w.write_seeds(base)
    mp.setattr(fit, "CODE", "CODE-X")
    mp.setattr(mod, "CODE", "CODE-X")
    if registered == "yes":
        mod.register(scope)
    elif registered in ("other_key", "other_code"):
        w.rows.append({"kind": "reg", "id": fit.ENS[scope], "h": "1", "params_sha": "WRONG" if registered == "other_key" else mod.key_of(scope),
                       "code_sha": "CODE-X" if registered == "other_key" else "WRONG"})
    return w


def check_compute_refused(mod, mp, tmp, state):
    w = full_flow(mod, mp, tmp, registered=state)
    try:
        mod.compute("dev")
    except SystemExit as e:
        assert "не зарегистрирован" in str(e), str(e)
        assert not store.path(fit.ENS["dev"], fit.H, 0).exists() and not store.meta_path(fit.ENS["dev"], fit.H).exists(), "ряд записан при отказе"
        return
    raise AssertionError(f"расчёт без регистрации ({state}) выполнен")


@pytest.mark.parametrize("state", ["no", "other_key", "other_code"])
def test_compute_refused_without_matching_registration(monkeypatch, tmp_path, state):
    check_compute_refused(fit, monkeypatch, tmp_path, state)


def check_register_then_compute(mod, mp, tmp):
    w = full_flow(mod, mp, tmp, registered="yes")
    ids = [r["id"] for r in w.rows if r["kind"] == "reg"]
    assert ids == ["T2-C3-CARD", fit.ENS["dev"]] and not store.path(fit.ENS["dev"], fit.H, 0).exists(), "регистрация (карточка и ряд) — до появления ряда"
    mod.register("dev")
    assert [r["id"] for r in w.rows if r["kind"] == "reg"] == ids, "повторная регистрация дописала дубли"
    mod.compute("dev")
    pq = store.path(fit.ENS["dev"], fit.H, 0)
    assert pq.exists() and json.loads(store.meta_path(fit.ENS["dev"], fit.H).read_text())["key"] == mod.key_of("dev")
    before = pq.read_bytes()
    try:
        mod.compute("dev")
    except FileExistsError:
        assert pq.read_bytes() == before
        return
    raise AssertionError("готовый ряд перезаписан")


def test_register_before_compute_no_duplicates_no_overwrite(monkeypatch, tmp_path):
    check_register_then_compute(fit, monkeypatch, tmp_path)


def test_compute_result_is_geometric_mean_of_stored_seeds(monkeypatch, tmp_path):
    full_flow(fit, monkeypatch, tmp_path)
    fit.compute("dev")
    e = store.load(fit.ENS["dev"], fit.H, 0)
    ds = [store.load(fit.BASE["dev"], fit.H, s).sort_values(["date", "ticker"]).reset_index(drop=True) for s in SEEDS]
    e = e.sort_values(["date", "ticker"]).reset_index(drop=True)
    assert np.array_equal(e["f"].to_numpy(), np.exp(np.mean([np.log(d["f"].to_numpy(dtype="float64")) for d in ds], axis=0)))


@pytest.mark.parametrize("tag,old,new", [
    ("no_registration_check", 'if not reg or reg[0]["params_sha"] != key_of(scope) or reg[0]["code_sha"] != CODE:', "if False:"),
    ("key_not_compared", 'or reg[0]["params_sha"] != key_of(scope)', ""),
    ("code_not_compared", ' or reg[0]["code_sha"] != CODE:', ":"),
])
def test_registration_mutants_caught(monkeypatch, tmp_path, tag, old, new):
    m = mutant("fit", (old, new), tag="reg_" + tag)
    caught_any = False
    for state in ("no", "other_key", "other_code"):
        d = tmp_path / state
        d.mkdir()
        with monkeypatch.context() as mp:
            caught_any |= caught(check_compute_refused, m, mp, d, state)
    assert caught_any, tag


@pytest.mark.parametrize("tag,old,new", [
    ("overwrite_allowed", "    if pq.exists():\n        raise FileExistsError", "    if False:\n        raise FileExistsError"),
    ("register_duplicates", "        if not _reg_rows(i):\n", "        if True:\n"),
])
def test_register_compute_mutants_caught(monkeypatch, tmp_path, tag, old, new):
    m = mutant("fit", (old, new), tag="rc_" + tag)
    with monkeypatch.context() as mp:
        assert caught(check_register_then_compute, m, mp, tmp_path), tag


def check_jensen_guard(mod, mp, tmp):
    full_flow(mod, mp, tmp)
    orig = mod.geo
    mp.setattr(mod, "geo", lambda fr: orig(fr).assign(F=lambda d: d["F"] * 3.0))   # завышенный ансамбль: потеря выше среднего потерь зёрен
    try:
        mod.compute("dev")
    except SystemExit as e:
        assert "Йенсен" in str(e) and not store.path(fit.ENS["dev"], fit.H, 0).exists()
        return
    raise AssertionError("ряд с нарушенным неравенством Йенсена записан")


def test_jensen_inequality_guard_stops_before_writing(monkeypatch, tmp_path):
    check_jensen_guard(fit, monkeypatch, tmp_path)
    m = mutant("fit", ("    if float(gain.min()) < -JENSEN_TOL:", "    if False:"), tag="jensen_off")
    (tmp_path / "m").mkdir()
    with monkeypatch.context() as mp:
        assert caught(check_jensen_guard, m, mp, tmp_path / "m")


def check_dev_strict(mod, mp, tmp):
    w = World(mp, tmp, accepted=True)
    w.write_seeds("T2-X2a", years=(2017, 2018, 2019, 2020, 2021, 2022))   # одно зерно (все) содержит даты 2022
    try:
        mod.seed_frames("dev")
    except SystemExit as e:
        assert "2022" in str(e)
        return
    raise AssertionError("в dev допущены даты ≥ 2022")


def test_dev_series_strictly_before_2022(monkeypatch, tmp_path):
    (tmp_path / "m").mkdir()
    check_dev_strict(fit, monkeypatch, tmp_path)
    m = mutant("fit", ("d[\"date\"].dt.year.max() > 2021", "d[\"date\"].dt.year.max() > 2022"), tag="dev_2022_allowed")
    with monkeypatch.context() as mp:
        assert caught(check_dev_strict, m, mp, tmp_path / "m")
    w = World(monkeypatch, tmp_path, accepted=True)
    w.write_seeds("T2-FULL", years=(2017, 2018, 2019, 2020, 2021, 2022))
    assert set(fit.seed_frames("full")) == set(SEEDS)   # full — вся история 2017–2025


def test_real_dev_ensemble_series_strictly_before_2022_if_present():
    p = store.path(fit.ENS["dev"], fit.H, 0)
    if p.exists():
        assert store.load(fit.ENS["dev"], fit.H, 0)["date"].dt.year.max() <= 2021
