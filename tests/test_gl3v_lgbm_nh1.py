"""В26-H1: h1 на опоре новой HAR-J — известный ответ (без опоры = действующий код побитно), PIT опоры, вид O без строк без опоры, подложенные ошибки, ворота `--full` и `--t19` на синтетике.

Реальные файлы не читаются. Мир — синтетика листа H1F (`test_gl3v_lgbm_h1f_syn`), опора — честная синтетическая оценка (расширяющееся среднее прошлых целей, `t_max < date`).
Мутанты: опора обучающих строк внутривыборочная; строка без опоры попала в обучение вида O; опора сдвинута на строку вперёд.
"""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from test_gl3v_lgbm_h1f_syn import DEV, SHA, feats_of, make_inp, panel_full, sp_small, write_vorota

from models_v2.gl3v.lgbm_h1a import metrics
from models_v2.gl3v.lgbm_h1f import devcmp, pipe, score
from models_v2.gl3v.lgbm_h1f import spec as s1f
from models_v2.gl3v.lgbm_h1f.vorota import Refusal
from models_v2.gl3v.lgbm_nh1 import design, dev, gate, spec, steps, support
from models_v2.gl3v.lgbm_t19 import cut
from models_v2.gl3v.t3 import eng

C = s1f.CANDS["H1-5.VOL"]  # в синтетике — без баров; код тот же
SP = sp_small()


def make_sup(pr: pd.DataFrame, t_max_shift: int = 1) -> pd.DataFrame:
    """Честная синтетическая опора на строках пар: f — расширяющееся среднее целей ПРЕДЫДУЩИХ строк бумаги; с 2015-10-01; t_max = tp_max = date − 1 день."""
    s = pr[["ticker", "date", "tp"]].copy()
    s["rv"] = pr["y"].to_numpy()
    g = pr.groupby("ticker", sort=False)["y"]
    f = g.transform(lambda v: v.shift(1).expanding().mean())
    s["f"] = np.where(pr["date"] >= pd.Timestamp("2015-10-01"), f, np.nan)
    for c, k in zip(spec.EXTRA[1:5], (0.1, 0.2, 0.3, 0.4)):
        s[c] = np.where(s["f"].notna(), k * np.log(s["f"].fillna(1.0)), np.nan)
    s["repl"], s["rannij"] = False, (pr["date"] < pd.Timestamp("2017-01-01")).astype(int)
    s["t_max"] = s["tp_max"] = pr["date"] - pd.Timedelta(days=t_max_shift)
    return s


@pytest.fixture(scope="module")
def W():
    P = panel_full()
    Pd = P[P["date"] <= DEV].reset_index(drop=True)
    inp_f, inp_d = make_inp(P), make_inp(Pd)
    F_f, F_d = feats_of(P), feats_of(Pd)
    return {"inp_full": inp_f, "inp_dev": inp_d, "X_full": pipe.matrix(C, inp_f, F_f), "X_dev": pipe.matrix(C, inp_d, F_d), "F_full": F_f, "F_dev": F_d}


def al_of(inp, sup=None):
    return support.align(inp[0], make_sup(inp[0]) if sup is None else sup)


# --- известный ответ -------------------------------------------------------------------------------------------------------------------------------------
def test_known_answer_no_support_equals_acting_code_bitwise(W):
    mine = steps.run(W["inp_dev"], W["X_dev"], SP, spec.STEPS_DEV, 3)
    saved = pipe.run(C, W["inp_dev"], W["F_dev"], SP, spec.STEPS_DEV, 3)
    d = devcmp.diff(mine, saved)
    assert d["keys_equal"] and d["bitwise"] and d["max_dln_f"] == 0.0


# --- PIT, выравнивание -----------------------------------------------------------------------------------------------------------------------------------
def test_pit_honest_support_passes_and_covers_2017(W):
    al = al_of(W["inp_dev"])
    support.check_pit(al)
    assert support.has(al)[(al["date"] >= pd.Timestamp("2017-01-01")).to_numpy()].all()


def test_mutant_insample_support_is_caught(W):
    """Опора обучающих строк видела цель строки (оценка по всей выборке): последняя дата обучения ≥ даты прогноза — отказ."""
    sup = make_sup(W["inp_dev"][0])
    sup["t_max"] = sup["tp_max"] = sup["date"].max()
    with pytest.raises(support.SupportError):
        support.check_pit(al_of(W["inp_dev"], sup))
    sup2 = make_sup(W["inp_dev"][0])
    sup2["tp_max"] = sup2["tp"]  # оценка видела цель самой строки
    with pytest.raises(support.SupportError):
        support.check_pit(al_of(W["inp_dev"], sup2))


def test_mutant_shift_support_forward_is_caught(W):
    sup = make_sup(W["inp_dev"][0])
    cols = [c for c in sup.columns if c not in ("ticker", "date")]
    sh = sup.copy()
    sh[cols] = sup.groupby("ticker")[cols].shift(-1)  # опора на строку вперёд
    with pytest.raises(support.SupportError):
        al_of(W["inp_dev"], sh)


def test_support_read_refuses_date_after_limit(tmp_path):
    with pytest.raises(support.SupportError):
        support.read(tmp_path / "x.parquet", pd.Timestamp("2026-03-02"))


# --- виды ------------------------------------------------------------------------------------------------------------------------------------------------
def test_design_views(W):
    inp, X2 = W["inp_dev"], W["X_dev"]
    al = al_of(inp)
    ok = support.has(al)
    (_, XP, yP, offP, vP, cP), _ = design.apply("P", inp, X2, al)[0], None
    assert XP.shape[1] == X2.shape[1] + 7 and list(cP[-7:]) == list(spec.EXTRA) and vP.all() and np.array_equal(yP, inp[2])
    assert np.isnan(XP[~ok, -7:]).all() and np.isfinite(XP[ok, -7:]).all()
    (_, XO, yO, offO, vO, _), _ = design.apply("O", inp, X2, al)[0], None
    assert np.array_equal(XO, X2, equal_nan=True) and np.array_equal(vO, ok)
    np.testing.assert_allclose(yO[ok] + offO[ok], inp[2][ok], rtol=0, atol=1e-12)
    np.testing.assert_allclose(offO[ok], np.log(al["f"].to_numpy(float)[ok]))
    (_, XPO, yPO, _, vPO, _), _ = design.apply("PO", inp, X2, al)[0], None
    assert XPO.shape == XP.shape and np.array_equal(yPO, yO) and np.array_equal(vPO, ok)
    with pytest.raises(ValueError):
        design.apply("X", inp, X2, al)


def _expected_fit(pr, valid, Y):
    return int(((pr["tp"] <= pd.Timestamp(Y - 2, 12, 31)) & valid).sum())


def test_vid_o_rows_without_support_not_in_training(W):
    inp, X2 = W["inp_dev"], W["X_dev"]
    pr, al = inp[0], al_of(inp)
    (_, X, y, off, valid, _), _ = design.apply("O", inp, X2, al)[0], None
    Y = 2017
    sp = {**SP, "hp": {**SP["hp"], "n_jobs": 1}}
    n = steps.tr_step(pr, X, y, off, valid, Y, sp, 42, True)["meta"]
    fit = eng.make_split(pr, Y, sp)[0]
    assert 0 < n["n_fit"] == int(valid[fit].sum()) < len(fit)  # часть строк обучения без опоры исключена


def test_mutant_no_support_rows_in_training_is_caught(W):
    inp, X2 = W["inp_dev"], W["X_dev"]
    pr, al = inp[0], al_of(inp)
    (_, X, y, off, valid, _), _ = design.apply("O", inp, X2, al)[0], None
    sp = {**SP, "hp": {**SP["hp"], "n_jobs": 1}}
    fit = eng.make_split(pr, 2017, sp)[0]
    bad = steps.tr_step(pr, X, y, off, np.ones(len(pr), bool), 2017, sp, 42, False)["meta"]  # мутант: маска «все строки»
    assert bad["n_fit"] == len(fit) != int(valid[fit].sum())  # проверка выше (n_fit == строки с опорой) на мутанте падает


def test_vid_o_es_or_test_row_without_support_refused(W):
    inp, X2 = W["inp_dev"], W["X_dev"]
    al = al_of(inp)
    (pr, X, y, off, valid, _), _ = design.apply("O", inp, X2, al)[0], None
    es = eng.make_split(pr, 2017, SP)[1]
    v = valid.copy()
    v[es[0]] = False
    with pytest.raises(ValueError):
        steps.tr_step(pr, X, y, off, v, 2017, SP, 42, False)


# --- ворота ----------------------------------------------------------------------------------------------------------------------------------------------
class Fake:
    def __init__(self, W, hook=None):
        self.W, self.hook, self.years, self.reads, self.calls = W, hook, spec.STEPS_FULL, [], []

    def inputs(self, c):
        self.calls.append("inputs")
        self.hook and self.hook()
        return self.W["inp_full"], self.W["F_full"]

    def spec(self):
        return SP

    def support(self, pr, h=1):
        return support.align(pr, make_sup(pr))

    def base(self):
        return self.W["base"]


@pytest.fixture(scope="module")
def G(W):
    vid = "P"
    inp_v, X, _, _ = dev.prepare(vid, type("E", (), {"inputs": lambda s, c: (W["inp_dev"], W["F_dev"]), "support": lambda s, pr: al_of(W["inp_dev"])})(), C)
    mine = steps.run(inp_v, X, SP, spec.STEPS_DEV, 3)
    full_inp, _ = design.apply(vid, W["inp_full"], W["X_full"], al_of(W["inp_full"]))
    fm = steps.run(full_inp, _, SP, spec.STEPS_FULL, 3)
    base = metrics.geo(fm["ens"]).assign(f=lambda d: d["f"] * 1.05)
    return {"vid": vid, "dev": mine, "base": base, "W": {**W, "base": base}}


def setup(tmp_path, monkeypatch, G, **kw):
    out, docs, vp = tmp_path / "out", tmp_path / "docs", tmp_path / "VOROTA.csv"
    name = spec.name(G["vid"], kw.get("t19", False))
    write_vorota(vp, name=name, sha=SHA, status=kw.get("status", s1f.READY))
    dev.save(G["dev"], spec.paths(G["vid"], out)["dev"])
    (out / "N.DEV_EQUAL.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    monkeypatch.setattr(s1f, "BASE_M17_FULL", score.m17_full(score.build_L(G["base"])))
    monkeypatch.setattr(spec, "GOAL_FULL", 9.0)
    monkeypatch.setattr(spec, "BASE", C)  # синтетика без баров: набор VOL, код тот же
    return {"out": out, "docs": docs, "vorota_path": vp, "sha": SHA}


class Spy(Fake):
    def inputs(self, c):
        raise AssertionError("данные читаются при отказе")


def test_full_refuses_before_reading_data(tmp_path, monkeypatch, G):
    kw = setup(tmp_path, monkeypatch, G)
    for bad in ({"sha": "b" * 64}, {"vorota_path": tmp_path / "net.csv"}):
        with pytest.raises(Refusal):
            gate.full(G["vid"], Spy(G["W"]), **{**kw, **bad})
    write_vorota(kw["vorota_path"], name=spec.name("P"), sha=SHA, status="запрещено")
    with pytest.raises(Refusal):
        gate.full("P", Spy(G["W"]), **kw)
    assert not (kw["out"] / "H1-N.OBA.P.GATE_LOCK").exists()


def test_full_lock_before_read_one_opening_and_files(tmp_path, monkeypatch, G):
    kw = setup(tmp_path, monkeypatch, G)
    p = spec.paths("P", kw["out"], kw["docs"])
    env = Fake(G["W"], hook=lambda: pytest.fail("замка нет до чтения") if not p["lock"].exists() else None)
    r = gate.full("P", env, threads=3, **kw)
    assert r["passed"] == "да" and p["res_csv"].is_file() and p["res_md"].is_file() and p["series"].is_file()
    with pytest.raises(Refusal):
        gate.full("P", Fake(G["W"]), **kw)
    assert abs(r["m17_dev"] - devcmp.m17_dev_of(G["dev"]["ens"])) <= spec.TOL


def test_full_without_dev_mark_refused(tmp_path, monkeypatch, G):
    kw = setup(tmp_path, monkeypatch, G)
    (kw["out"] / "N.DEV_EQUAL.json").unlink()
    with pytest.raises(Refusal):
        gate.full("P", Spy(G["W"]), **kw)


def test_full_abort_leaves_lock_and_blocks_repeat(tmp_path, monkeypatch, G):
    kw = setup(tmp_path, monkeypatch, G)
    p = spec.paths("P", kw["out"], kw["docs"])
    e = Fake(G["W"])
    e.support = lambda pr, h=1: (_ for _ in ()).throw(RuntimeError("сбой"))
    with pytest.raises(RuntimeError):
        gate.full("P", e, **kw)
    assert p["lock"].exists() and p["abort"].exists()
    with pytest.raises(Refusal):
        gate.full("P", Fake(G["W"]), **kw)


class FakeT19(Fake):
    def inputs(self, c):
        self.calls.append("inputs")
        return self.W["inp_full"], self.W["X_full"]


def test_t19_refuses_without_row_and_runs_once(tmp_path, monkeypatch, G):
    monkeypatch.setattr(cut, "N_TEST", int((G["W"]["inp_full"][0]["date"].dt.year == 2019).sum()))
    kw = setup(tmp_path, monkeypatch, G, t19=True)
    with pytest.raises(Refusal):
        gate.t19("O", Spy(G["W"]), **kw)  # строки для O нет
    r = gate.t19("P", FakeT19(G["W"]), threads=3, **kw)
    assert r["n_test"] == cut.N_TEST and np.isfinite(r["m17_test"]) and r["passed"] in ("да", "нет")
    assert (kw["out"] / "OPENINGS.jsonl").read_text().count("\n") == 1
    with pytest.raises(Refusal):
        gate.t19("P", FakeT19(G["W"]), **kw)


def test_t19_training_pairs_end_2017(W):
    pr = W["inp_full"][0]
    fit = eng.make_split(pr, 2019, SP)[0]
    assert pr.loc[fit, "tp"].max() <= pd.Timestamp("2017-12-31")
    assert replace(spec.BASE).name == "H1-5.OBA"


def test_t19_real_env_class_runs_whole_path(tmp_path, monkeypatch, G):
    """В28-H1T19: путь `_t19` на объекте НАСТОЯЩЕГО `EnvT19` (подделаны только чтение файлов и размер HP); до правки — AttributeError: нет `spec`."""
    from models_v2.gl3v.lgbm_h1f import pipe as h1f_pipe
    from models_v2.gl3v.lgbm_nh1 import env as E
    from models_v2.gl3v.lgbm_t19 import h1
    W = G["W"]
    monkeypatch.setattr(cut, "N_TEST", int((W["inp_full"][0]["date"].dt.year == 2019).sum()))
    kw = setup(tmp_path, monkeypatch, G, t19=True)
    monkeypatch.setattr(h1, "prepare", lambda c, ext, log=None: (W["inp_full"], W["X_full"]))
    monkeypatch.setattr(h1f_pipe, "spec_full", lambda: SP)
    monkeypatch.setattr(support, "read_t19", lambda general, t19, until: make_sup(W["inp_full"][0]))
    env = E.EnvT19(tmp_path)
    assert type(env) is E.EnvT19
    r = gate.t19("P", env, threads=3, **kw)
    assert r["n_test"] == cut.N_TEST and np.isfinite(r["m17_test"]) and np.isfinite(r["m17_val2018"])
    assert (kw["out"] / "OPENINGS.jsonl").read_text().count("\n") == 1


def test_env_contract_every_env_call_in_gate_exists_on_real_classes():
    """Каждый `env.<имя>` в `_full` / `_t19` есть у настоящего класса окружения (ловит ошибку сигнатуры, невидимую на подделке с лишними методами)."""
    import ast
    import inspect

    from models_v2.gl3v.lgbm_nh1 import env as E
    tree = ast.parse(inspect.getsource(gate))
    for fn, cls in (("_full", E.Env), ("_t19", E.EnvT19)):
        node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn)
        used = {a.attr for a in ast.walk(node) if isinstance(a, ast.Attribute) and isinstance(a.value, ast.Name) and a.value.id == "env"}
        assert used, fn
        inst = cls("dev") if cls is E.Env else cls()
        missing = sorted(u for u in used if not hasattr(inst, u))
        assert not missing, f"{fn}: у {cls.__name__} нет {missing}"


def test_cli_unknown_flag_and_vid_refused():
    from models_v2.gl3v.lgbm_nh1 import __main__ as M
    with pytest.raises(SystemExit) as e:
        M.main(["--wat"])
    assert e.value.code == 2
    with pytest.raises(SystemExit):
        spec.name("X")
