"""В10-H1G: `--gate` для H1-5.OBA — отказы до чтения данных, замок до чтения, одно открытие, все файлы результата, `--check`. Синтетика; реальные данные не читаются.

Мутанты: проверки условий заменены пустыми; замок после чтения (копия `gate.py`); проверка ряда VOL снята; повтор разрешён; сравнение с VOL без проверки ключей.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_gl3v_lgbm_h1f_syn import mutant, write_mark
from test_gl3v_lgbm_h1g_syn import OBA, VOL, ObaEnv, setup_oba, world, world_oba  # noqa: F401

from models_v2.gl3v.lgbm_h1f import devcmp, pipe
from models_v2.gl3v.lgbm_h1f import spec as s1f
from models_v2.gl3v.lgbm_h1f import vorota
from models_v2.gl3v.lgbm_h1f.vorota import Refusal
from models_v2.gl3v.lgbm_h1g import compare, gate, leaves, runner, spec


class Spy(ObaEnv):
    """Любое обращение к данным — ошибка: отказ обязан случиться до него."""

    def inputs(self, c):
        raise AssertionError("данные читаются при отказе")

    base = saved = inputs


def _P(s):
    return spec.paths(spec.cand(OBA), s["out"], s["docs"], s["vol_out"])


def _touch(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("x", encoding="utf-8")


def tree(root: Path) -> list:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


CASES = {
    "status": ({"status": "запрещено"}, None), "sha": ({"sha": "b" * 64}, None), "other_candidate": ({"name": VOL}, None),
    "no_file": ({}, lambda s: s["vorota_path"].unlink()),
    "mark_sha": ({}, lambda s: write_mark(s["out"], name=OBA, sha="c" * 64)), "mark_not_ok": ({}, lambda s: write_mark(s["out"], name=OBA, ok=False)),
    "no_mark": ({}, lambda s: _P(s)["mark"].unlink()),
    "result_exists": ({}, lambda s: _touch(_P(s)["res_csv"])), "lock_exists": ({}, lambda s: _touch(_P(s)["lock"])),
    "no_vol_series": ({}, lambda s: _P(s)["vol_series"].unlink()),
}
PATCH = {"status": "check_row", "sha": "check_row", "other_candidate": "check_row", "no_file": "check_row", "mark_sha": "check_mark",
         "mark_not_ok": "check_mark", "no_mark": "check_mark", "result_exists": "_fresh", "lock_exists": "_fresh"}


def attempt(tmp_path, monkeypatch, w, case: str, g=gate):
    """(исключение или None, дерево файлов до, после) — отказ не должен создавать файлов."""
    kw, prep = CASES[case]
    s = setup_oba(tmp_path, monkeypatch, w, **kw)
    if prep:
        prep(s)
    before = tree(tmp_path)
    try:
        g.gate(OBA, Spy(w), **s)
        exc = None
    except (Refusal, AssertionError) as e:
        exc = e
    return exc, before, tree(tmp_path)


@pytest.mark.parametrize("case", list(CASES))
def test_gate_refuses_before_reading_and_creates_nothing(world_oba, tmp_path, monkeypatch, case):
    exc, before, after = attempt(tmp_path, monkeypatch, world_oba, case)
    assert isinstance(exc, Refusal), f"{case}: ожидался отказ, получено {exc!r}"
    assert before == after, f"{case}: отказ создал файлы {set(after) - set(before)}"


@pytest.mark.parametrize("case", [c for c in CASES if c in PATCH and c != "lock_exists"])
def test_mutant_condition_removed_is_caught(world_oba, tmp_path, monkeypatch, case):
    """Подложенная ошибка: проверка условия заменена пустой — отказа нет, гейт дошёл до чтения данных (Spy)."""
    if PATCH[case] == "_fresh":
        monkeypatch.setattr(gate, "_fresh", lambda p, sha: False)
    else:
        monkeypatch.setattr(vorota, PATCH[case], lambda *a, **k: None)
    exc, _, _ = attempt(tmp_path, monkeypatch, world_oba, case)
    assert not isinstance(exc, Refusal)


def test_mutant_vol_series_check_removed_is_caught(world_oba, tmp_path, monkeypatch):
    m = mutant("models_v2.gl3v.lgbm_h1g.gate", ('if not Path(p["vol_series"]).is_file():', "if False:"))
    exc, _, _ = attempt(tmp_path, monkeypatch, world_oba, "no_vol_series", g=m)
    assert not isinstance(exc, Refusal)


def test_candidate_without_bars_refused_by_this_package(world_oba, tmp_path, monkeypatch):
    s = setup_oba(tmp_path, monkeypatch, world_oba, name=VOL)
    before = tree(tmp_path)
    with pytest.raises(Refusal, match="без баров"):
        gate.gate(VOL, Spy(world_oba), **s)
    assert tree(tmp_path) == before


def test_lock_exists_before_data_read_and_mutant_after_read_is_caught(world_oba, tmp_path, monkeypatch):
    s = setup_oba(tmp_path / "a", monkeypatch, world_oba)
    seen = []
    gate.gate(OBA, ObaEnv(world_oba, hook=lambda: seen.append(_P(s)["lock"].exists())), **s)
    assert seen == [True], "замок обязан существовать до чтения данных"
    s2 = setup_oba(tmp_path / "b", monkeypatch, world_oba)
    g = mutant("models_v2.gl3v.lgbm_h1g.gate", ('lock = open(p["lock"], "x", encoding="utf-8")', 'lock = open("/dev/null", "w")'),
               ("        return _open(c, env, p, sha, threads, t0)", '        r = _open(c, env, p, sha, threads, t0)\n        open(p["lock"], "x").close()\n        return r'))
    seen2 = []
    g.gate(OBA, ObaEnv(world_oba, hook=lambda: seen2.append(_P(s2)["lock"].exists())), **s2)
    assert seen2 == [False], "мутант «замок после чтения» отличим от честного (True)"


FILES = ("res_md", "res_csv", "series", "lock", "parts", "meta", "feat", "listya", "nan_csv", "compare_csv", "compare_md")


def test_gate_runs_once_writes_all_outputs_and_check_is_clean(world_oba, tmp_path, monkeypatch):
    s = setup_oba(tmp_path, monkeypatch, world_oba)
    r = gate.gate(OBA, ObaEnv(world_oba), **s)
    p = _P(s)
    assert r["passed"] == "нет" and all(Path(p[k]).is_file() for k in FILES) and all(p["seed"](x).is_file() for x in spec.SEEDS)
    ls = Path(p["listya"]).read_text(encoding="utf-8").splitlines()
    assert ls[0] == ",".join(leaves.COLS) and len(ls) == 1 + 3 * 3 * 9
    before = tree(tmp_path)
    with pytest.raises(Refusal, match="уже открывались"):
        gate.gate(OBA, Spy(world_oba), **s)
    assert tree(tmp_path) == before
    assert gate.check(OBA, ObaEnv(world_oba), out=s["out"], docs=s["docs"], vol_out=s["vol_out"], sha=s["sha"]) == []
    assert tree(tmp_path) == before, "--check ничего не пишет"
    assert gate.check(OBA, ObaEnv(world_oba), out=s["out"], docs=s["docs"], vol_out=s["vol_out"], sha="d" * 64)[0].startswith("код изменён")


@pytest.mark.parametrize("victim", ["nan_csv", "compare_csv", "compare_md", "listya", "feat"])
def test_check_catches_tampered_extra_files(world_oba, tmp_path, monkeypatch, victim):
    s = setup_oba(tmp_path, monkeypatch, world_oba)
    gate.gate(OBA, ObaEnv(world_oba), **s)
    p = _P(s)
    f = Path(p[victim])
    if victim == "feat":
        d = pd.read_parquet(f)
        d.loc[d.index[0], "lx"] = 123.0 if pd.isna(d.loc[d.index[0], "lx"]) else np.nan
        d.to_parquet(f)
    elif victim == "listya":
        f.write_text("\n".join(f.read_text(encoding="utf-8").splitlines()[:-1]) + "\n", encoding="utf-8")
    else:
        f.write_text(f.read_text(encoding="utf-8").replace("1", "2", 1), encoding="utf-8")
    assert gate.check(OBA, ObaEnv(world_oba), out=s["out"], docs=s["docs"], vol_out=s["vol_out"], sha=s["sha"])


def test_check_without_files_reports_missing(world_oba, tmp_path, monkeypatch):
    s = setup_oba(tmp_path, monkeypatch, world_oba)
    assert gate.check(OBA, ObaEnv(world_oba), out=s["out"], docs=s["docs"], vol_out=s["vol_out"], sha=s["sha"])[0].startswith("нет файлов")


@pytest.mark.parametrize("what", ["base", "vol"])
def test_base_or_vol_mismatch_removes_lock_and_computes_nothing(world_oba, tmp_path, monkeypatch, what):
    s = setup_oba(tmp_path, monkeypatch, world_oba)
    mod, name = (s1f, "BASE_M17_FULL") if what == "base" else (spec, "VOL_M17_FULL")
    monkeypatch.setattr(mod, name, getattr(mod, name) + 1e-3)
    env = ObaEnv(world_oba)
    with pytest.raises(Refusal, match="сверка"):
        gate.gate(OBA, env, **s)
    p = _P(s)
    assert not p["lock"].exists() and not p["series"].exists() and not p["res_csv"].exists() and "saved" not in env.calls and not p["progress"].exists()


def test_dev_part_mismatch_aborts_keeps_lock_and_writes_no_result(world_oba, tmp_path, monkeypatch):
    s = setup_oba(tmp_path, monkeypatch, world_oba)
    saved = {k: {x: v.copy() for x, v in d.items()} for k, d in world_oba["saved_oba"].items() if k != "meta"}
    saved["ens"][42].loc[saved["ens"][42].index[5], "f"] *= 1.0000001
    with pytest.raises(RuntimeError, match="dev-часть расходится"):
        gate.gate(OBA, ObaEnv(world_oba, saved=saved), **s)
    p = _P(s)
    assert p["lock"].exists() and p["abort"].exists() and not p["res_csv"].exists() and not p["series"].exists() and not p["listya"].exists()


def test_vol_with_other_keys_stops_after_lock_without_result(world_oba, tmp_path, monkeypatch):
    """Если строк у OBA и VOL разное число (или ключи иные) — стоп: результат не пишется, замок и запись об остановке остаются."""
    w = {**world_oba, "vol_series": world_oba["vol_series"].iloc[:-3].reset_index(drop=True)}
    s = setup_oba(tmp_path, monkeypatch, w)
    with pytest.raises(ValueError, match="несравнимы|различаются"):
        gate.gate(OBA, ObaEnv(world_oba), **s)
    p = _P(s)
    assert p["lock"].exists() and p["abort"].exists() and not p["res_csv"].exists() and not p["compare_csv"].exists()


def test_compare_known_answers_effect_sign_and_keys(world_oba):
    w = world_oba
    vol, base = w["vol_series"], w["vol_series"]
    best = vol.assign(f=1.05 * vol["rv"].where(vol["rv"] > 0, vol["f"]))     # прогноз ≈ факт (+5 %): QLIKE ≈ 0,001 — лучше любого синтетического
    bad = best.assign(f=10 * best["f"])                                       # QLIKE 1,40 при ошибке в 10 раз — хуже синтетического VOL
    r = compare.build(best, vol, bad, w["Fo_full"])
    assert r["effect_vs_vol_pct"] > 0 and r["effect_vs_base_pct"] > r["effect_vs_vol_pct"] > 0 and r["m17_full_cand"] < r["m17_full_vol"] < r["m17_full_base"]
    assert compare.build(vol, best, bad, w["Fo_full"])["effect_vs_vol_pct"] < 0, "кандидат хуже VOL — знак минус"
    assert r["n_rows_cand"] == r["n_rows_vol"] == r["n_rows_base"] and r["n_pairs"] == len(vol)
    with pytest.raises(ValueError, match="несравнимы"):
        compare.build(best, vol.iloc[:-1], base, w["Fo_full"])
    m = mutant("models_v2.gl3v.lgbm_h1g.compare", ("100 * (mv - mc) / mv", "100 * (mc - mv) / mv"))
    assert m.build(best, vol, bad, w["Fo_full"])["effect_vs_vol_pct"] < 0, "мутант «знак эффекта» отличим"


def test_nan_table_matches_independent_count(world_oba):
    w = world_oba
    s, F = w["geo_oba"], w["Fo_full"].set_index(["date", "ticker"])
    want: dict = {}
    for d, t in zip(s["date"], s["ticker"]):  # независимый перебор строк ряда
        row = F.loc[(d, t)]
        c = want.setdefault(d.year, [0, 0, 0, 0, 0])
        c[0] += 1
        for i, k in enumerate(("vol20", "vol60", "lx", "lx5"), start=1):
            c[i] += int(np.isnan(row[k]))
    got = compare.nan_table(w["Fo_full"], s)
    assert {int(r.year): [r.n_rows, r.nan_vol20, r.nan_vol60, r.nan_lx, r.nan_lx5] for r in got.itertuples()} == want
    assert sum(v[3] for v in want.values()) > 0 and set(want) == set(range(2017, 2026))


# ---- возобновление счёта ----

class Counter:
    """Счётчик обучений единиц: вызовы `pipe.chain` / `pipe.tr` по зёрнам; `stop_at` — (вид, зерно), где процесс «убивают» (KeyboardInterrupt, без записи об остановке)."""

    def __init__(self, monkeypatch, stop_at=None):
        self.calls, self.stop_at = [], stop_at
        for kind in ("chain", "tr"):
            orig = getattr(pipe, kind)
            monkeypatch.setattr(pipe, kind, lambda *a, _o=orig, _k=kind, **k: self._call(_k, a[3], _o, a, k))

    def _call(self, kind, seed, orig, a, k):
        if self.stop_at == (kind, seed):
            raise KeyboardInterrupt
        self.calls.append((kind, seed))
        return orig(*a, **k)


def test_interrupted_gate_resumes_from_cache_and_equals_clean_run(world_oba, tmp_path, monkeypatch):
    s = setup_oba(tmp_path / "a", monkeypatch, world_oba)
    cnt = Counter(monkeypatch, stop_at=("tr", 43))
    with pytest.raises(KeyboardInterrupt):
        gate.gate(OBA, ObaEnv(world_oba), **s)
    p = _P(s)
    assert cnt.calls == [("chain", 42), ("tr", 42), ("chain", 43)] and p["lock"].exists() and not p["abort"].exists() and not p["res_csv"].exists()
    assert sorted(f.name for f in Path(p["progress"]).iterdir()) == ["SHA", "s42.chain.pkl", "s42.tr.pkl", "s43.chain.pkl"]
    cnt.stop_at = None
    cnt.calls.clear()  # продолжение: обучаются только недостающие единицы
    r = gate.gate(OBA, ObaEnv(world_oba), **s)
    assert cnt.calls == [("tr", 43), ("chain", 44), ("tr", 44)] and not Path(p["progress"]).exists() and all(Path(p[k]).is_file() for k in FILES)
    s2 = setup_oba(tmp_path / "b", monkeypatch, world_oba)
    r2 = gate.gate(OBA, ObaEnv(world_oba), **s2)  # чистый прогон без обрыва
    p2 = _P(s2)
    pd.testing.assert_frame_equal(pd.read_parquet(p["series"]), pd.read_parquet(p2["series"]))
    assert r["m17_full"] == r2["m17_full"] and Path(p["listya"]).read_text(encoding="utf-8") == Path(p2["listya"]).read_text(encoding="utf-8")
    assert gate.check(OBA, ObaEnv(world_oba), out=s["out"], docs=s["docs"], vol_out=s["vol_out"], sha=s["sha"]) == []


def test_resume_refused_after_abort_other_sha_or_without_progress(world_oba, tmp_path, monkeypatch):
    s = setup_oba(tmp_path, monkeypatch, world_oba)
    Counter(monkeypatch, stop_at=("chain", 43))
    with pytest.raises(KeyboardInterrupt):
        gate.gate(OBA, ObaEnv(world_oba), **s)
    p = _P(s)
    (Path(p["progress"]) / "SHA").write_text("f" * 64, encoding="utf-8")  # след прерванного счёта другого кода
    with pytest.raises(Refusal, match="следа прерванного"):
        gate.gate(OBA, Spy(world_oba), **s)
    (Path(p["progress"]) / "SHA").write_text(s["sha"], encoding="utf-8")
    Path(p["abort"]).write_text("x", encoding="utf-8")  # запись об остановке: повтор отказан
    with pytest.raises(Refusal, match="уже открывались"):
        gate.gate(OBA, Spy(world_oba), **s)


def test_runner_equals_pipe_run_bitwise_and_cache_is_bound_to_code_and_inputs(world_oba, tmp_path, monkeypatch):
    w, c = world_oba, spec.cand(OBA)
    mine, rows = runner.run(c, w["inp_full"], w["Fo_full"], w["sp"], s1f.STEPS_FULL, 3, tmp_path / "c", "s" * 64)
    d = devcmp.diff(mine, w["mine_oba"])
    assert d["ok"] and d["max_dln_f"] == 0.0 and len(rows) == 81
    cnt = Counter(monkeypatch)
    again, rows2 = runner.run(c, w["inp_full"], w["Fo_full"], w["sp"], s1f.STEPS_FULL, 3, tmp_path / "c", "s" * 64)
    assert cnt.calls == [] and rows2 == rows and devcmp.diff(again, w["mine_oba"])["ok"], "всё из кэша, обучений нет"
    with pytest.raises(runner.CacheError):
        runner.run(c, w["inp_full"], w["Fo_full"], w["sp"], s1f.STEPS_FULL, 3, tmp_path / "c", "t" * 64)  # другой код
    other = w["Fo_full"].assign(lx=w["Fo_full"]["lx"] + 1.0)
    with pytest.raises(runner.CacheError):
        runner.run(c, w["inp_full"], other, w["sp"], s1f.STEPS_FULL, 3, tmp_path / "c", "s" * 64)  # другие признаки
    bad = mutant("models_v2.gl3v.lgbm_h1g.runner", ('if d["sha"] != sha or d["x2"] != x2:', "if False:"))
    bad.run(c, w["inp_full"], other, w["sp"], s1f.STEPS_FULL, 3, tmp_path / "c", "t" * 64)  # мутант «кэш не привязан» молча берёт чужие ряды
