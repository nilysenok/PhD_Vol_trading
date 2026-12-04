"""В4-H1F: синтетический мир для тестов (17 бумаг, 2014–2026, редкие даты) и среда `FakeEnv` вместо реальных данных.

Мир: панель с `volume`, `rv`, тремя признаками; пары (date, tp, y) строятся как у `common.data` — цель следующей строки бумаги, ПОСЛЕ отсечки по дате.
`world` — модульная фикстура: ряды полного прогона (шаги 2017–2025) и dev-прогона (шаги 2017–2021 на панели date ≤ 2021-12-31). Никаких реальных файлов.
"""
from __future__ import annotations

import importlib
import json
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h1a import metrics, vol
from models_v2.gl3v.lgbm_h1f import pipe, score, spec
from models_v2.gl3v.t3 import core

DEV = pd.Timestamp("2021-12-31")
NAME = "H1-5.VOL"
SHA = "a" * 64
XC = ["x0", "x1", "x2"]


def panel_full(step: int = 10) -> pd.DataFrame:
    d = pd.bdate_range("2014-01-01", "2026-02-27")[::step]
    g, parts = np.random.default_rng(7), []
    for k, t in enumerate(data.TICKERS):
        v = np.exp(g.normal(12, 0.4, len(d)))
        rv = np.exp(g.normal(-9 + 0.1 * k, 0.4, len(d)) + 0.1 * np.log(v / v.mean()))
        x = g.normal(size=(len(d), 3))
        parts.append(pd.DataFrame({"date": d, "ticker": t, "rv": rv, "volume": v, **{c: x[:, i] for i, c in enumerate(XC)}}))
    return pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)


def make_inp(p: pd.DataFrame) -> tuple:
    """(pr, X, y, off, valid, cols) как `c2core.matrix2`: цель — RV следующей строки бумаги внутри панели (после отсечки)."""
    gb = p.groupby("ticker", sort=False)
    pr = p.assign(y=gb["rv"].shift(-1), tp=gb["date"].shift(-1)).dropna(subset=["y"]).reset_index(drop=True)
    return pr, pr[XC].to_numpy(float), np.log(pr["y"].to_numpy(float) + core.EPS), np.zeros(len(pr)), np.ones(len(pr), bool), list(XC)


def sp_small() -> dict:
    hp = {"num_leaves": 4, "min_child_samples": 5, "learning_rate": 0.2, "n_estimators": 8}
    return {"boost": "gbdt", "esy": 1, "feat": "mix_nan", "metric": "l2", "ntrees": None, "refit": None, "split": "P", "hp": {}, "perm": None,
            "hp_by_year": {str(Y): dict(hp) for Y in range(2014, 2027)}}


def feats_of(p: pd.DataFrame, fn=vol.volume_feats) -> pd.DataFrame:
    return fn(p[["date", "ticker", "volume"]])[["date", "ticker", "vol20", "vol60"]]


class FakeEnv:
    """Интерфейс `real.Env` на синтетике; `hook` вызывается в начале `inputs` (проверка, что замок уже есть); `calls` — журнал обращений."""

    def __init__(self, w: dict, hook=None):
        self.w, self.hook, self.calls, self.years, self.reads = w, hook, [], spec.STEPS_FULL, []

    def inputs(self, c):
        self.calls.append("inputs")
        if self.hook:
            self.hook()
        return self.w["inp_full"], self.w["F_full"]

    def base(self):
        self.calls.append("base")
        return self.w["base"]

    def spec(self):
        return self.w["sp"]

    def saved(self, c):
        self.calls.append("saved")
        return self.w["saved"]


@pytest.fixture(scope="module")
def world():
    P = panel_full()
    Pd = P[P["date"] <= DEV].reset_index(drop=True)
    c, sp = spec.CANDS[NAME], sp_small()
    inp_f, inp_d, F_f, F_d = make_inp(P), make_inp(Pd), feats_of(P), feats_of(Pd)
    mine_f = pipe.run(c, inp_f, F_f, sp, spec.STEPS_FULL, 3)
    saved = pipe.run(c, inp_d, F_d, sp, spec.STEPS_DEV, 3)
    base = metrics.geo(mine_f["chain"])[["date", "ticker", "rv", "f"]]
    return {"P": P, "Pd": Pd, "c": c, "sp": sp, "inp_full": inp_f, "inp_dev": inp_d, "F_full": F_f, "F_dev": F_d, "mine_full": mine_f,
            "saved": saved, "base": base, "base_m17": score.m17_full(score.build_L(base))}


def write_vorota(path: Path, name: str = NAME, sha: str = SHA, status: str = spec.READY) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"candidate,status,code_sha256,date,note\n{name},{status},{sha},2026-12-04,тест\n", encoding="utf-8")


def write_mark(out: Path, name: str = NAME, sha: str = SHA, ok: bool = True) -> None:
    p = spec.paths(spec.CANDS[name], out)["mark"]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"candidate": name, "code_sha256": sha, "ok": ok}), encoding="utf-8")


def mutant(modname: str, *pairs: tuple) -> types.ModuleType:
    """Копия модуля с подложенной ошибкой: каждая пара (старое, новое) заменяется один раз; старого текста нет — AssertionError."""
    mod = importlib.import_module(modname)
    src = Path(mod.__file__).read_text(encoding="utf-8")
    for old, new in pairs:
        assert old in src, f"в {modname} нет фрагмента {old!r}"
        src = src.replace(old, new, 1)
    ns = types.ModuleType(modname + "_mut")
    ns.__file__ = mod.__file__
    exec(compile(src, mod.__file__, "exec"), ns.__dict__)
    return ns


def setup_gate(tmp_path, monkeypatch, w: dict, **kw) -> dict:
    """Каталоги на tmp_path, VOROTA.csv с разрешением, отметка dev-equal, цель и база синтетики."""
    out, docs, vp = tmp_path / "out", tmp_path / "docs", tmp_path / "VOROTA.csv"
    write_vorota(vp, **{k: v for k, v in kw.items() if k in ("name", "sha", "status")})
    write_mark(out)
    c = replace(w["c"], goal=kw.get("goal", 0.0), m17_dev=score.m17_dev(geo_with_tp(w)))
    monkeypatch.setitem(spec.CANDS, NAME, c)
    monkeypatch.setattr(spec, "BASE_M17_FULL", w["base_m17"])
    return {"out": out, "docs": docs, "vorota_path": vp, "sha": SHA}


def geo_with_tp(w: dict) -> pd.DataFrame:
    """Ряд ансамбля full (геометрическое среднее зёрен) с t⁺ — то, что `gate` оценивает."""
    pr = w["inp_full"][0]
    return metrics.geo(w["mine_full"]["ens"]).merge(pr[["date", "ticker", "tp"]], on=["date", "ticker"], how="left")


def test_world_is_sane(world):
    assert len(world["inp_full"][0]) > 4000 and world["inp_full"][0]["date"].dt.year.max() == 2026
    assert world["inp_dev"][0]["tp"].max() <= DEV and world["saved"]["ens"][42]["date"].max() <= DEV
    assert set(world["mine_full"]["ens"][42]["date"].dt.year) == set(range(2017, 2026))
