"""T3, цикл C14: движок обучения шага h1. Первая модель (ES-фаза) — как у `T3c2.RG4`; набор признаков — подмножество столбцов матрицы основы плюс добавленные столбцы g5, g22; TR — финальная модель.

Шаг Y (P-деление `eng.make_split`, эмбарго t⁺ = 1 сессия, ES по блоку Y−1, patience 50). Без дообучения прогноз теста — первой моделью (набор «все 234», без добавок ≡ RG4 до K1p побитно).
С дообучением (TR, как C10) — финальная модель на всех закрытых парах t⁺ ≤ 31.12.(Y−1) с n = best_iteration; прогноз ES-блока (`f_es`, вход K1p) — всегда первой моделью.
g5 = ln f5 (рекомендованная LightGBM h5 `T3S3.h5.S1`, КЛ0, зерно 42) и g22 = ln геометрического среднего зёрен `T3c3.NOES` (h22) соединяются по (date, ticker) без сдвига; вне рядов — NaN (Д4).
PIT рядов — по их мета: модель года m обучена на закрытых парах (n_fit ≤ числа пар с t⁺ ≤ 31.12.(m−2)), применена не раньше года m (№ 102). После регистрации файл не правится.
"""
from __future__ import annotations
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.t3 import c2core, core, eng, keys
from models_v2.gl3v.t3c5 import fit as f5
from models_v2.gl3v.t3c12 import fit as f12
from models_v2.gl3v.t3c13 import fit as f13
from models_v2.gl3v.t3c14 import spec as S

warnings.filterwarnings("ignore", message="X does not have valid feature names")


def spec_of(scope: str = "dev") -> dict:
    """Спецификация `T3c2.RG4` (`chain_h1.json`); на full шаги ≥ 2022 — медиана выборов 2018–2021 (`hp_ext`, как у `T3c5.RG4f`)."""
    sp = json.loads(S.CHAIN1.read_text())["spec"]
    assert sp["ntrees"] is None, "h1: ранняя остановка по блоку Y−1"
    return f5.hp_ext(sp) if scope == "full" else sp


def load_g5(scope: str) -> pd.DataFrame:
    """ln f5 по (date, ticker): dev — 2017–2021; full — плюс 2022–2025. Читаются только date, ticker, f; дубли ключа — отказ."""
    parts = [pd.read_parquet(S.H5_FILES[s], columns=["date", "ticker", "f"]) for s in ("dev",) + (("full",) if scope == "full" else ())]
    d = pd.concat(parts, ignore_index=True)
    assert not d.duplicated(["date", "ticker"]).any(), "дубль (date, ticker) в ряде h5"
    assert np.isfinite(d["f"]).all() and (d["f"] > 0).all()
    return d.assign(g5=np.log(d["f"].to_numpy(float) + S.EPS))[["date", "ticker", "g5"]]


def load_g22(scope: str) -> pd.DataFrame:
    """ln геометрического среднего прогнозов h22 по зёрнам 42–44: g22 = mean_s ln(f_s + ε). Читаются только date, ticker, f; ключи зёрен обязаны совпасть."""
    fr = [pd.read_parquet(p, columns=["date", "ticker", "f"]) for p in S.g22_files(scope)]
    base = fr[0][["date", "ticker"]]
    for d in fr:
        assert not d.duplicated(["date", "ticker"]).any() and d[["date", "ticker"]].equals(base), "ряды зёрен h22 с разными ключами"
        assert np.isfinite(d["f"]).all() and (d["f"] > 0).all()
    g = np.mean([np.log(d["f"].to_numpy(float) + S.EPS) for d in fr], axis=0)
    return base.assign(g22=g)


def load_g(extra: tuple, scope: str) -> pd.DataFrame:
    out = None
    for c, ld in (("g5", load_g5), ("g22", load_g22)):
        if c in extra:
            g = ld(scope)
            out = g if out is None else out.merge(g, on=["date", "ticker"], how="outer")
    return out


def g22_pit(steps: list, tp22: pd.Series) -> list:
    """Нарушения PIT ряда h22 по мета шагов: обучение не позже 31.12.(Y−2) и не более закрытых пар (№ 102). Пусто — всё в порядке."""
    bad = []
    for s in steps:
        y = int(s["year"])
        cut = pd.Timestamp(y - 2, 12, 31)
        closed = int((tp22 <= cut).sum())
        if pd.Timestamp(s["max_tp_fit"]) > cut:
            bad.append(f"шаг {y}: max_tp_fit {s['max_tp_fit']} позже 31.12.{y - 2}")
        if int(s["n_fit"]) > closed:
            bad.append(f"шаг {y}: n_fit {s['n_fit']} > закрытых пар {closed} («закрыто + 1»)")
    return bad


def check_pit(scope: str, extra: tuple = ("g5", "g22")) -> list:
    """Нарушения PIT рядов g по их реальным мета-файлам (dev, для full — и full). Пусто — нарушений нет."""
    scopes = ("dev",) + (("full",) if scope == "full" else ())
    bad = []
    if "g5" in extra:
        pr5 = c2core.matrix2(5, "mix_med", "ln", scope)[0]
        steps = [s for sc in scopes for s in (lambda d: d.get("steps") or d.get("models"))(json.loads(S.H5_META[sc].read_text()))]
        bad += ["h5: " + b for b in f13.h5_pit(steps, pr5["tp"])]
    if "g22" in extra:
        pr22 = c2core.matrix2(22, "mix_med", "ln", scope)[0]
        for p in S.g22_meta("full" if scope == "full" else "dev"):
            steps = json.loads(p.read_text())["steps"]
            bad += [f"h22 {p.name}: " + b for b in g22_pit(steps, pr22["tp"])]
    return bad


def attach(pr: pd.DataFrame, X: np.ndarray, cols: list, extra: tuple, g: pd.DataFrame, perm: int | None = None) -> tuple:
    """(pr2, X2, cols2): к матрице основы добавлены столбцы extra. Соединение по (date, ticker) без сдвига; порядок строк сохраняется; perm — блочная перестановка внутри бумаги (контроль к2)."""
    assert not g.duplicated(["date", "ticker"]).any(), "дубль (date, ticker) в ряде g"
    m = pr[["date", "ticker"]].merge(g, on=["date", "ticker"], how="left")
    assert len(m) == len(pr) and (m["date"].to_numpy() == pr["date"].to_numpy()).all() and (m["ticker"].to_numpy() == pr["ticker"].to_numpy()).all(), "соединение g изменило строки"
    E = np.column_stack([m[c].to_numpy(float) for c in extra])
    if perm is not None:
        E = E[eng.perm_rows(pr, int(perm))]
    pr2 = pr.copy()
    for j, c in enumerate(extra):
        pr2[c] = E[:, j]
    return pr2, np.column_stack([X, E]), list(cols) + list(extra)


def fit_step(pr, X, y, Y: int, spec: dict, seed: int, cfg: S.Cfg, cols: list, aligned: bool = True) -> dict:
    """Шаг Y: прогноз теста, прогноз ES-блока первой моделью, метаданные. Утверждения — границы PIT и состав обучения (№ 99, № 100, № 228, «год Y»)."""
    idx = S.own_names(cols, cfg.feats)
    Xs = f12.select(pr, X, cols, idx, aligned)
    fit, es, test, ref = eng.make_split(pr, Y, spec)
    cut, cut2 = pd.Timestamp(Y - 1, 12, 31), pd.Timestamp(Y - 2, 12, 31)
    assert (pr.loc[test, "date"].dt.year == Y).all() and not np.intersect1d(ref, test).size, "тест не год Y или пары года Y в обучении"
    assert pr.loc[fit, "tp"].max() <= cut2, "первая модель: обучение с t⁺ после 31.12.(Y−2) (эмбарго h, № 228)"
    assert not np.intersect1d(fit, es).size, "блок ES в обучении первой модели (№ 99)"
    assert pr.loc[es, "tp"].max() <= cut, "блок ES не закрыт к 31.12.(Y−1)"
    t0 = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = lgb.LGBMRegressor(**eng._params(spec, S.H, seed, Y, None)).fit(Xs[fit], y[fit], eval_set=[(Xs[es], y[es])], callbacks=[lgb.early_stopping(core.PATIENCE, verbose=False)])
    bi = int(m.best_iteration_ or 0)
    meta = {"year": Y, "n_fit": len(fit), "n_es": len(es), "n_test": len(test), "best_iteration": bi, "n_trees_es": int(m.booster_.num_trees()), "max_tp_fit": str(pr.loc[fit, "tp"].max().date())}
    mf = m
    if cfg.refit:
        assert pr.loc[ref, "tp"].max() <= cut, "финальная модель: пара с t⁺ > 31.12.(Y−1) («год Y» в обучении)"
        assert set(es) <= set(ref) and len(ref) == int((pr["tp"] <= cut).sum()), "финальная модель обязана включать все закрытые пары (№ 100)"
        mf = lgb.LGBMRegressor(**eng._params(spec, S.H, seed, Y, max(1, bi))).fit(Xs[ref], y[ref])
        assert mf.booster_.num_trees() == max(1, bi), "число деревьев финальной модели ≠ best_iteration"
        meta |= {"n_ref": len(ref), "max_tp_ref": str(pr.loc[ref, "tp"].max().date())}
    k2 = ["date", "ticker"]
    te = pr.loc[test, k2].assign(rv=pr.loc[test, "y"].to_numpy(), f=eng._pred(mf, Xs, test))
    ed = pr.loc[es, k2].assign(rv=pr.loc[es, "y"].to_numpy(), f_es=eng._pred(m, Xs, es), step=Y)
    meta |= {"n_trees": int(mf.booster_.num_trees()), "n_features": len(idx), "leaves": f12.leaves(mf), "warnings": sorted({str(x.message) for x in w}), "fit_sec": round(time.time() - t0, 3)}
    return {"test": te, "es": ed, "meta": meta}


def forecast(cfg: S.Cfg, seed: int, scope: str, years=None, mat=None, g=None, perm: int | None = None) -> tuple:
    """(прогноз теста, прогноз ES, мета шагов, имена признаков). `mat` — `c2core.matrix2(1, ...)`, `g` — кадр `load_g` (для тестов); perm — контроль к2: переставляются добавленные
    столбцы, а без добавок — столбцы набора."""
    spec = spec_of(scope)
    pr, X, y, _, _, cols = mat or c2core.matrix2(S.H, spec["feat"], "ln", scope)
    aligned = True
    if cfg.extra:
        pr, X, cols = attach(pr, X, cols, cfg.extra, g if g is not None else load_g(cfg.extra, scope), perm)
    elif perm:
        idx = S.own_names(cols, cfg.feats)
        X = X.copy()
        X[:, idx] = X[eng.perm_rows(pr, int(perm))][:, idx]
        aligned = False
    parts = [fit_step(pr, X, y, Y, spec, seed, cfg, cols, aligned) for Y in (years or S.SCOPES[scope])]
    fc, es = (pd.concat([q[k] for q in parts], ignore_index=True) for k in ("test", "es"))
    assert np.isfinite(fc["f"]).all() and (fc["f"] > 0).all()
    return fc, es, [q["meta"] for q in parts], [cols[i] for i in S.own_names(cols, cfg.feats)]


def run_series(k: str, cfg: S.Cfg, seed: int, scope: str, perm: bool = False) -> None:
    """Ряд ступени k, зерно seed: регистрация до расчёта; PIT рядов g; готовый ряд не перезаписывается; запись атомарна."""
    pq, esq, js = S.files(k, scope, (seed,), perm)[0], S.es_files(k, scope, (seed,), perm)[0], S.meta_path(k, scope, seed, perm)
    keys.refuse_overwrite(pq, esq, js)
    S.registered(k, cfg, scope, ".perm" if perm else "")
    if cfg.extra:
        bad = check_pit(scope, cfg.extra)
        if bad:
            raise SystemExit("PIT рядов g нарушен — расчёт не начат: " + "; ".join(bad))
    fc, es, steps, cols = forecast(cfg, seed, scope, perm=seed if perm else None)
    meta = {"cfg": k, "id": S.label(k) + (".perm" if perm else "") + (".full" if scope == "full" else ""), "h": S.H, "seed": seed, "scope": scope, "perm": perm, "stage_cfg": cfg.__dict__,
            "spec": spec_of(scope), "lightgbm": lgb.__version__, "n_features": len(cols), "features": cols if cfg.feats != "all" else None, "features_extra": list(cfg.extra),
            "code_sha": S.code_sha(), "data_sha": keys.data_sha(), "g_sha": S.g_sha(cfg.extra, scope), "steps": steps}
    for p, d in ((pq, fc), (esq, es)):
        d.to_parquet(Path(p).with_suffix(".tmp"))
        os.replace(Path(p).with_suffix(".tmp"), p)
    js.write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=float))
