"""В10-H1G: dev-часть полного прогона = dev-прогону побитно (PIT в масштабе, с признаками диапазона), `--dev-equal` и отметка, листья цепочки и повтор открытой версии VOL.
Синтетика (мир H1F + lx, lx5); реальные данные не читаются.

Мутанты: признак диапазона видит будущее (сдвиг на 25 строк) и центрированное окно lx5 ломают равенство «полный ↔ dev»; число деревьев «обучено» вместо «в прогнозе»;
порядок обучения нарушен; пересчитанный ряд VOL отличается от сохранённого на 1e-12 — отказ без записи.
"""
from __future__ import annotations

import io
import json
from dataclasses import replace

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from test_gl3v_lgbm_h1f_syn import mutant
from test_gl3v_lgbm_h1g_bars import write
from test_gl3v_lgbm_h1g_syn import OBA, VOL, ObaEnv, feats_oba, world, world_oba  # noqa: F401

from models_v2.gl3v.lgbm_h1a import guard, rng
from models_v2.gl3v.lgbm_h1f import devcmp, pipe
from models_v2.gl3v.lgbm_h1f import gate as g1f
from models_v2.gl3v.lgbm_h1f import spec as s1f
from models_v2.gl3v.lgbm_h1f.vorota import Refusal
from models_v2.gl3v.lgbm_h1g import bars, dev_equal, leaves, spec, vol_leaves


def dev_diff(w, shift: int = 0):
    """diff(полный прогон, dev-прогон на панели ≤ 2021-12-31) на dev-окне с признаками lx, lx5 (`shift` — подложенная ошибка «видит будущее»)."""
    c, sp = w["co"], w["sp"]
    full = pipe.run(c, w["inp_full"], feats_oba(w["P"], shift), sp, s1f.STEPS_FULL, 3)
    dev = pipe.run(c, w["inp_dev"], feats_oba(w["Pd"], shift), sp, s1f.STEPS_DEV, 3)
    return devcmp.diff(full, dev, devcmp.dev_keys(w["inp_full"][0]))


def test_honest_full_run_dev_part_equals_dev_run_bitwise(world_oba):
    d = devcmp.diff(world_oba["mine_oba"], world_oba["saved_oba"], devcmp.dev_keys(world_oba["inp_full"][0]))
    assert d["ok"] and d["max_dln_f"] == 0.0 and d["keys_equal"] and set(d["parts"]) == set(devcmp.PARTS) and all(v == 0.0 for v in d["parts"].values())


def test_mutant_range_feature_sees_future_breaks_equality(world_oba):
    assert not dev_diff(world_oba, shift=25)["ok"], "хвост dev-панели видит 2022+ в полном прогоне: равенство обязано ломаться"


def test_real_lx_function_is_causal_in_scale_and_mutant_centered_window_is_caught(tmp_path):
    """Реальная `rng.lx_feats` на синтетических барах: таблица по окну до середины = таблице по полному окну на общих датах (побитно); центрированное lx5 — нет."""
    b = rng.synthetic_bars(days=30)
    write(tmp_path, "AAA", b)
    mid = pd.Timestamp(sorted(b["begin"].dt.normalize().unique())[20])
    short, whole = bars.load_bars(tmp_path, "AAA", mid), bars.load_bars(tmp_path, "AAA", spec.FWD_FROM)

    def head(fn):
        a, c = fn(short, 2).set_index("date"), fn(whole, 2).set_index("date")
        return a, c.loc[: a.index.max()]

    a, c = head(rng.lx_feats)
    assert len(a) >= 15 and np.array_equal(a.to_numpy(), c.to_numpy(), equal_nan=True)
    bad = mutant("models_v2.gl3v.lgbm_h1a.rng", ('out["lx"].rolling(ROLL5, min_periods=ROLL5)', 'out["lx"].rolling(ROLL5, min_periods=ROLL5, center=True)'))
    a2, c2 = head(bad.lx_feats)
    assert not np.array_equal(a2.to_numpy(), c2.to_numpy(), equal_nan=True)


def _dev_env(w, saved):
    return ObaEnv(w, scope="dev", saved=saved)


def _mark(out):
    return s1f.paths(s1f.CANDS[OBA], out)["mark"]


def test_dev_equal_writes_mark_with_sha_on_success(world_oba, tmp_path, monkeypatch):
    m17 = devcmp.m17_dev_of(world_oba["saved_oba"]["ens"])
    monkeypatch.setitem(s1f.CANDS, OBA, replace(world_oba["co"], m17_dev=m17))
    r = dev_equal.run(OBA, _dev_env(world_oba, world_oba["saved_oba"]), out=tmp_path, sha="s" * 64, cache=tmp_path / "c")
    assert r["ok"] and r["max_dln_f"] == 0.0 and r["m17_dev"] == m17 and not (tmp_path / "c").exists()
    d = json.loads(_mark(tmp_path).read_text(encoding="utf-8"))
    assert d["code_sha256"] == "s" * 64 and d["ok"] is True and d["candidate"] == OBA


def test_dev_equal_failure_or_wrong_expected_m17_writes_no_mark(world_oba, tmp_path, monkeypatch):
    m17 = devcmp.m17_dev_of(world_oba["saved_oba"]["ens"])
    monkeypatch.setitem(s1f.CANDS, OBA, replace(world_oba["co"], m17_dev=m17))
    bad = {k: {s: f.copy() for s, f in v.items()} for k, v in world_oba["saved_oba"].items() if k != "meta"}
    bad["tr_raw"][44].loc[bad["tr_raw"][44].index[0], "f"] *= 1.001
    r = dev_equal.run(OBA, _dev_env(world_oba, bad), out=tmp_path, sha="s" * 64, cache=tmp_path / "c")
    assert not r["ok"] and r["max_dln_f"] > 0 and not _mark(tmp_path).exists()
    monkeypatch.setitem(s1f.CANDS, OBA, replace(world_oba["co"], m17_dev=m17 + 1e-4))
    r = dev_equal.run(OBA, _dev_env(world_oba, world_oba["saved_oba"]), out=tmp_path, sha="s" * 64, cache=tmp_path / "c")  # единицы — из кэша первого вызова
    assert r["max_dln_f"] == 0.0 and not r["ok"] and not _mark(tmp_path).exists()


def test_dev_scope_rejects_dates_after_cut_and_bar_cut_is_not_later_than_h1a():
    assert spec.BAR_CUT["dev"] == guard.BAR_CUT == pd.Timestamp("2021-12-31") and spec.BAR_CUT["full"] == guard.FWD_FROM
    assert spec.BAR_CUT["dev"] <= spec.BAR_CUT["full"] <= spec.FWD_FROM


# ---- листья ----

def tiny_es_model(final: bool = False):
    g = np.random.default_rng(0)
    X = g.normal(size=(500, 3))
    y = X[:, 0] + 0.5 * g.normal(size=500)
    kw = dict(num_leaves=5, learning_rate=0.1, min_child_samples=5, verbose=-1, n_jobs=1, random_state=1)
    if final:
        return lgb.LGBMRegressor(n_estimators=13, **kw).fit(X[:350], y[:350]), X
    return lgb.LGBMRegressor(n_estimators=300, **kw).fit(X[:350], y[:350], eval_set=[(X[350:], y[350:])], callbacks=[lgb.early_stopping(5, verbose=False)]), X


def manual_leaves(m, n: int) -> int:
    t = m.booster_.trees_to_dataframe()
    return int(t[(t["tree_index"] < n) & t["split_feature"].isna()].shape[0])


def test_info_known_answer_counts_trees_and_leaves():
    m, X = tiny_es_model()
    bi, n = int(m.best_iteration_), int(m.booster_.num_trees())
    assert 3 < bi < 300 and n == bi, "остановка сработала; бустер усечён до best_iteration (LightGBM 4.6)"
    assert leaves.info(m) == {"trees": n, "leaves": manual_leaves(m, n), "best_iteration": bi}
    assert np.array_equal(m.predict(X), m.predict(X, num_iteration=n))
    f, _ = tiny_es_model(final=True)
    j = leaves.info(f)
    assert j == {"trees": 13, "leaves": manual_leaves(f, 13), "best_iteration": 0} and j["leaves"] > 13
    bad = mutant("models_v2.gl3v.lgbm_h1g.leaves", ('int(sum(t["num_leaves"] for t in trees))', 'int(trees[0]["num_leaves"])'))
    assert bad.info(m)["leaves"] != leaves.info(m)["leaves"], "мутант «листья только первого дерева» отличим"


def test_record_restores_class_keeps_order_and_does_not_change_predictions():
    base = lgb.LGBMRegressor
    m0, X = tiny_es_model()
    with leaves.record() as log:
        m1, _ = tiny_es_model()
        m2, _ = tiny_es_model(final=True)
        assert lgb.LGBMRegressor is not base
    assert lgb.LGBMRegressor is base and log == [m1, m2] and np.array_equal(m0.predict(X), m1.predict(X))
    with pytest.raises(ZeroDivisionError), leaves.record():
        1 / 0
    assert lgb.LGBMRegressor is base


@pytest.fixture(scope="module")
def recorded(world_oba):
    """Один проход VOL (синтетика) под записью моделей: (ряды, деревья и листья 81 модели по порядку обучения)."""
    w, c = world_oba, s1f.CANDS[VOL]
    with leaves.record() as models:
        mine = pipe.run(c, w["inp_full"], w["F_full"], w["sp"], s1f.STEPS_FULL, 3)
    return mine, [leaves.info(m) for m in models]


def test_rows_81_models_three_kinds_and_relation_first_final(recorded):
    mine, models = recorded
    assert len(models) == 81
    rs = leaves.rows(models, VOL, spec.SEEDS, s1f.STEPS_FULL)
    assert len(rs) == 81 and {r["kind"] for r in rs} == set(leaves.KINDS) and {r["seed"] for r in rs} == set(spec.SEEDS)
    for s in spec.SEEDS:
        for Y in s1f.STEPS_FULL:
            cell = {r["kind"]: r for r in rs if r["seed"] == s and r["step"] == Y}
            assert cell["tr_final"]["trees"] == max(1, cell["tr_first"]["best_iteration"])
            assert cell["tr_first"]["trees"] == cell["tr_first"]["best_iteration"] and all(c["leaves"] >= c["trees"] for c in cell.values())
    meta = mine["meta"]  # число деревьев цепочки и листьев финальной TR в метаданных шагов = записанным моделям
    for s in spec.SEEDS:
        assert [r["trees"] for r in rs if r["seed"] == s and r["kind"] == "chain"] == [m["n_trees"] for m in meta[s]["chain"]]
        assert [r["leaves"] for r in rs if r["seed"] == s and r["kind"] == "tr_final"] == [m["leaves"] for m in meta[s]["tr"]]
    mm = leaves.means(rs)
    assert set(mm) == set(leaves.KINDS) and all(v[2] == 27 for v in mm.values())
    assert mm["chain"][0] == np.mean([r["trees"] for r in rs if r["kind"] == "chain"])


class Fake:
    """Модель-заглушка: `trees` деревьев по `leaves` листьев; `best` — best_iteration_ (0 — без остановки)."""

    def __init__(self, trees: int, best: int = 0, leaves_per_tree: int = 3):
        self.best_iteration_, self.booster_, self.t, self.l = best, self, trees, leaves_per_tree

    def num_trees(self):
        return self.t

    def dump_model(self, num_iteration=-1):
        return {"tree_info": [{"num_leaves": self.l}] * self.t}


def fake_models(seeds=(42, 43), years=(2017, 2018)) -> list:
    """Порядок обучения `pipe.run`: на зерно — цепочка по шагам, затем (первая, финальная) TR по шагам. Деревьев: цепочка 5, 6; TR: первая 4 / 3, финальная столько же."""
    out = []
    for _ in seeds:
        out += [Fake(5, 5), Fake(6, 6)] + [m for t in (4, 3) for m in (Fake(t, t), Fake(t))]
    return out


def test_rows_known_answer_on_fake_models_and_refusals():
    ms = [leaves.info(m) for m in fake_models()]
    rs = leaves.rows(ms, VOL, (42, 43), (2017, 2018))
    assert [(r["seed"], r["step"], r["kind"], r["trees"], r["leaves"]) for r in rs[:6]] == [
        (42, 2017, "chain", 5, 15), (42, 2017, "tr_first", 4, 12), (42, 2017, "tr_final", 4, 12),
        (42, 2018, "chain", 6, 18), (42, 2018, "tr_first", 3, 9), (42, 2018, "tr_final", 3, 9)]
    assert len(rs) == 12 and rs[6]["seed"] == 43
    with pytest.raises(RuntimeError, match="моделей 11"):
        leaves.rows(ms[:-1], VOL, (42, 43), (2017, 2018))
    swapped = list(ms)
    swapped[2 + 0], swapped[2 + 3] = swapped[2 + 3], swapped[2 + 0]  # зерно 42: первая TR шага 2017 (4 дерева) и финальная шага 2018 (3) поменялись местами
    with pytest.raises(RuntimeError, match="порядок обучения"):
        leaves.rows(swapped, VOL, (42, 43), (2017, 2018))
    mutant_order = list(ms)
    mutant_order[2], mutant_order[3] = mutant_order[3], mutant_order[2]  # внутри шага 2017: финальная перед первой
    with pytest.raises(RuntimeError, match="порядок обучения"):
        leaves.rows(mutant_order, VOL, (42, 43), (2017, 2018))


def test_rows_count_of_real_pass_is_81(recorded):
    with pytest.raises(RuntimeError, match="моделей 80"):
        leaves.rows(recorded[1][:-1], VOL, spec.SEEDS, s1f.STEPS_FULL)


def test_csv_roundtrip_header_and_means_summary(recorded):
    rs = leaves.rows(recorded[1], VOL, spec.SEEDS, s1f.STEPS_FULL)
    txt = leaves.to_csv(rs)
    back = pd.read_csv(io.StringIO(txt))
    assert list(back.columns) == leaves.COLS and len(back) == 81 and back["leaves"].sum() == sum(r["leaves"] for r in rs)
    assert all(k in leaves.summary(rs) for k in leaves.KINDS)


# ---- повтор открытой версии VOL ----

def make_saved(tmp_path, w, mine=None) -> dict:
    """Сохранённые ряды «открытой версии» VOL на tmp_path тем же писателем, что у ворот H1F, и файл результата."""
    out, docs = tmp_path / "h1f", tmp_path / "docs"
    c = s1f.CANDS[VOL]
    p = spec.paths(c, out, docs, out)
    out.mkdir(parents=True, exist_ok=True)
    g1f._write_series(c, p, mine or w["mine_full"], w["inp_full"][0], {"candidate": VOL, "steps": (mine or w["mine_full"])["meta"]})
    p["res_csv"].parent.mkdir(parents=True, exist_ok=True)
    p["res_csv"].write_text("candidate\nH1-5.VOL\n", encoding="utf-8")
    return {"out": out, "docs": docs, "p": p, "cache": tmp_path / "cache"}


def test_vol_leaves_run_equal_series_writes_listya_once_and_removes_cache(world_oba, tmp_path):
    s = make_saved(tmp_path, world_oba)
    r = vol_leaves.run(VOL, ObaEnv(world_oba), out=s["out"], docs=s["docs"], cache=s["cache"])
    assert r["ok"] and r["max_dln_f"] == 0.0 and r["bitwise"] and r["rows"] == 81 and not s["cache"].exists()
    ls = pd.read_csv(s["p"]["listya"])
    assert len(ls) == 81 and list(ls.columns) == leaves.COLS and set(ls["candidate"]) == {VOL}
    with pytest.raises(Refusal, match="уже есть"):
        vol_leaves.run(VOL, ObaEnv(world_oba), out=s["out"], docs=s["docs"], cache=s["cache"])


@pytest.mark.parametrize("victim", ["series", "seed42", "parts"])
def test_vol_leaves_mismatch_with_saved_is_error_and_writes_nothing(world_oba, tmp_path, victim):
    """Известный ответ: ряд, отличающийся от сохранённого на 1e-12 в ln F, — отказ, LISTYA не создаётся (мутант «сверка снята» отличим: ok=True)."""
    s = make_saved(tmp_path, world_oba)
    p = s["p"]
    path = {"series": p["series"], "seed42": p["seed"](42), "parts": p["parts"]}[victim]
    d = pd.read_parquet(path)
    i = d.index[(d["part"] == "chain") & (d["seed"] == 43)][0] if victim == "parts" else d.index[3]
    d.loc[i, "f"] = d.loc[i, "f"] * (1 + 1e-12)
    d.to_parquet(path)
    res = vol_leaves.diff_saved(world_oba["mine_full"], world_oba["inp_full"][0], p)
    assert not res["ok"] and not res["bitwise"]
    if victim == "series":  # полный прогон команды — один раз (остальные пути проверены `diff_saved`)
        with pytest.raises(RuntimeError, match="не совпал"):
            vol_leaves.run(VOL, ObaEnv(world_oba), out=s["out"], docs=s["docs"], cache=s["cache"])
        assert not p["listya"].exists()


def test_vol_leaves_refusals(world_oba, tmp_path):
    s = make_saved(tmp_path, world_oba)

    class Spy(ObaEnv):
        def inputs(self, c):
            raise AssertionError("данные читаются при отказе")

    with pytest.raises(Refusal, match="сам --gate"):
        vol_leaves.run(OBA, Spy(world_oba), out=s["out"], docs=s["docs"])
    s["p"]["res_csv"].unlink()
    with pytest.raises(Refusal, match="не открыта"):
        vol_leaves.run(VOL, Spy(world_oba), out=s["out"], docs=s["docs"])
    assert not s["p"]["listya"].exists()
