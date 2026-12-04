"""В10-H1G: синтетический мир кандидата с диапазоном (H1-5.OBA) и среда `FakeEnv`. Мир H1F (`test_gl3v_lgbm_h1f_syn`) + признаки lx, lx5.

lx_d детерминирован по (бумага, дата) и причинен (значение дня d не зависит от других дней), lx5 — среднее lx за 5 последних строк бумаги, кончая d;
в каждой 13-й дате — NaN (день без сессии). Поэтому признаки на dev-панели равны признакам полной панели на общих датах (PIT в масштабе).
Реальные файлы не читаются.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from test_gl3v_lgbm_h1f_syn import DEV, SHA, FakeEnv, feats_of, geo_with_tp, make_inp, sp_small, write_mark, write_vorota, world  # noqa: F401

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h1a import metrics
from models_v2.gl3v.lgbm_h1f import pipe, score
from models_v2.gl3v.lgbm_h1f import spec as s1f
from models_v2.gl3v.lgbm_h1g import spec

OBA = "H1-5.OBA"
VOL = "H1-5.VOL"


def lx_of(P: pd.DataFrame, shift: int = 0) -> pd.DataFrame:
    """(date, ticker, lx, lx5) панели P; `shift` > 0 — подложенная ошибка «признак видит будущее» (значение берётся с строки d + shift)."""
    parts = []
    for k, t in enumerate(data.TICKERS):
        d = P.loc[P["ticker"] == t, "date"].sort_values().reset_index(drop=True)
        z = np.array([np.random.default_rng([k, x.toordinal()]).normal() for x in d])
        z[np.array([x.toordinal() % 13 == 0 for x in d])] = np.nan
        lx = pd.Series(z)
        lx5 = lx.rolling(5, min_periods=5).mean()
        if shift:
            lx, lx5 = lx.shift(-shift), lx5.shift(-shift)
        parts.append(pd.DataFrame({"date": d, "ticker": t, "lx": lx, "lx5": lx5}))
    return pd.concat(parts, ignore_index=True)


def feats_oba(P: pd.DataFrame, shift: int = 0) -> pd.DataFrame:
    F = feats_of(P).merge(lx_of(P, shift), on=["date", "ticker"], how="left", validate="one_to_one")
    return F.sort_values(["ticker", "date"]).reset_index(drop=True)


class ObaEnv(FakeEnv):
    """Интерфейс `lgbm_h1g.env.Env` на синтетике: `scope` full или dev; `hook` вызывается в начале `inputs`."""

    def __init__(self, w: dict, scope: str = "full", hook=None, saved=None):
        super().__init__(w, hook)
        self.scope, self._saved = scope, saved
        self.years = s1f.STEPS_FULL if scope == "full" else s1f.STEPS_DEV

    def inputs(self, c):
        self.calls.append("inputs")
        if self.hook:
            self.hook()
        k = "full" if self.scope == "full" else "dev"
        return self.w[f"inp_{k}"], self.w[f"Fo_{k}"]

    def saved(self, c):
        self.calls.append("saved")
        return self._saved if self._saved is not None else self.w["saved_oba"]


@pytest.fixture(scope="module")
def world_oba(world):
    P, Pd = world["P"], world["Pd"]
    c, sp = s1f.CANDS[OBA], world["sp"]
    w = dict(world)
    w.update({"Fo_full": feats_oba(P), "Fo_dev": feats_oba(Pd), "co": c})
    w["mine_oba"] = pipe.run(c, w["inp_full"], w["Fo_full"], sp, s1f.STEPS_FULL, 3)
    w["saved_oba"] = pipe.run(c, w["inp_dev"], w["Fo_dev"], sp, s1f.STEPS_DEV, 3)
    pr = w["inp_full"][0]
    w["geo_oba"] = metrics.geo(w["mine_oba"]["ens"]).merge(pr[["date", "ticker", "tp"]], on=["date", "ticker"], how="left")
    w["vol_series"] = geo_with_tp(world)
    return w


def setup_oba(tmp_path, monkeypatch, w: dict, **kw) -> dict:
    """Каталоги на tmp_path: VOROTA.csv с разрешением, отметка dev-equal, ряд VOL, цель и база синтетики, известные ответы VOL."""
    out, docs, vp, vol_out = tmp_path / "out", tmp_path / "docs", tmp_path / "VOROTA.csv", tmp_path / "vol"
    write_vorota(vp, **{"name": OBA, "sha": SHA, **{k: v for k, v in kw.items() if k in ("name", "sha", "status")}})
    write_mark(out, name=OBA)
    vol_out.mkdir(parents=True, exist_ok=True)
    w["vol_series"].to_parquet(vol_out / "H1-5.VOL.full.s0.parquet")
    c = replace(w["co"], goal=kw.get("goal", 0.0), m17_dev=score.m17_dev(w["geo_oba"]))
    monkeypatch.setitem(s1f.CANDS, OBA, c)
    monkeypatch.setattr(s1f, "BASE_M17_FULL", w["base_m17"])
    L = score.build_L(w["vol_series"])
    monkeypatch.setattr(spec, "VOL_M17_FULL", score.m17_full(L))
    monkeypatch.setattr(spec, "VOL_ROWS", len(L))
    return {"out": out, "docs": docs, "vorota_path": vp, "vol_out": vol_out, "sha": SHA}


def test_world_oba_is_sane(world_oba):
    w = world_oba
    assert list(w["Fo_full"].columns) == ["date", "ticker", "vol20", "vol60", "lx", "lx5"] and w["Fo_full"]["lx"].isna().any()
    assert set(w["mine_oba"]["ens"][42]["date"].dt.year) == set(range(2017, 2026)) and w["saved_oba"]["ens"][42]["date"].max() <= DEV
    assert len(w["geo_oba"]) == len(w["vol_series"]) == len(w["base"])
