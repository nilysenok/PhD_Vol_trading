"""UPR10: движок LightGBM h1 и h22 для ступеней упрощения. Базы воспроизводятся побитно: h1 — RG4 цикла 2 + K1p (`t3c5.fit` RG4f: ES, блок ES = год Y−1, K1p по ES-остаткам шага Y−1);
h22 — NOES цикла 3 (`t3c3.fit.fit_noes`: n = n_json без ES). Новые оси сверх баз: отбор входов по gain модели якоря (topk), потолок числа деревьев (trees), потолок num_leaves (leaves),
множитель min_data_in_leaf (mdl).

Отбор входов — PIT: на якоре Y сначала обучается модель со всеми входами на ТЕХ ЖЕ строках, что и итоговая (обучение t⁺ ≤ 31.12.(Y−2); блок ES — год Y−1, в обучение не входит, № 99, № 228);
берутся topk входов с наибольшим gain (при равенстве — по порядку столбцов), итоговая модель обучается только на них. Важность не видит ни одной пары с t⁺ после 31.12.(Y−2) и ни одной цели
теста: `sel_rows` — точка подмены для теста-мутанта «отбор по всей выборке», `importance` — для мутанта «отбор по ошибке на dev».
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.t3 import c2core, c2final, eng, keys, post
from models_v2.gl3v.t3c3 import fit as f3
from models_v2.gl3v.t3c5 import fit as f5

NJOBS = 2
ES = {1: True, 22: False}  # h1 — ранняя остановка по блоку Y−1, h22 — фиксированное n (NOES)


@dataclass(frozen=True)
class LCfg:
    """Спецификация LightGBM h1 / h22: h, зёрна и изменения базы. topk — число входов; trees — потолок деревьев (h1: ES внутри потолка; h22: n без ES); leaves — потолок num_leaves; mdl — множитель min_child_samples."""
    h: int
    seeds: tuple
    topk: int | None = None
    trees: int | None = None
    leaves: int | None = None
    mdl: int = 1


def top_k(gain: np.ndarray, k: int) -> np.ndarray:
    """Индексы k входов с наибольшей важностью (порядок столбцов сохраняется); равенство — по номеру столбца."""
    order = np.lexsort((np.arange(len(gain)), -np.asarray(gain, dtype=float)))
    return np.sort(order[:k])


def spec_of(h: int, scope: str) -> dict:
    """Спецификация базы: h1 — RG4 цикла 2 (на full — HP шагов ≥ 2022 по медиане 2018–2021, как `T3c5.RG4f`), h22 — NOES цикла 3."""
    return f5.spec_of("RG4f", scope) if h == 1 else f3.noes_spec()


def params(spec: dict, c: LCfg, seed: int, Y: int) -> dict:
    n = (c.trees or spec["ntrees"][0]) if not ES[c.h] else None
    p = eng._params(spec, c.h, seed, Y, n)
    p["n_jobs"] = NJOBS
    if ES[c.h] and c.trees:
        p["n_estimators"] = min(int(p["n_estimators"]), int(c.trees))
    if c.leaves:
        p["num_leaves"] = min(int(p["num_leaves"]), int(c.leaves))
    if c.mdl != 1:
        p["min_child_samples"] = int(p["min_child_samples"]) * int(c.mdl)
    return p


def split_rows(pr, Y: int, spec: dict) -> tuple:
    """(обучение, блок ES, тест): P-деление по t⁺, блок ES — год Y−1 (`t3.eng.make_split`). Точка подмены для мутантов № 99 и «эмбарго 1»."""
    fit, es, test, _ = eng.make_split(pr, Y, spec)
    return fit, es, test


def check_rows(pr, fit, es, Y: int) -> None:
    """№ 99, № 228: блок ES не в обучении; обучение закрыто по t⁺ на 31.12.(Y−2) (эмбарго по горизонту, не по дате); блок ES закрыт на 31.12.(Y−1)."""
    assert not np.intersect1d(fit, es).size, "блок ES входит в обучение (№ 99)"
    assert pr.loc[fit, "tp"].max() <= pd.Timestamp(Y - 2, 12, 31), "обучение с t⁺ после 31.12.(Y−2) (№ 228)"
    assert pr.loc[es, "tp"].max() <= pd.Timestamp(Y - 1, 12, 31), "блок ES с t⁺ после якоря (№ 228)"


def sel_rows(pr, fit, es, Y: int) -> np.ndarray:
    """Строки, на которых считается важность: те же, что у итоговой модели (подмена в тесте-мутанте — вся выборка)."""
    return fit


def importance(m) -> np.ndarray:
    """gain по входам модели якоря (по использованным деревьям); подмена в тесте-мутанте — важность по ошибке на dev."""
    return m.booster_.feature_importance(importance_type="gain")


def _train(X, y, fit, es, p: dict, h: int, cols) -> lgb.LGBMRegressor:
    m = lgb.LGBMRegressor(**p)
    if ES[h]:
        return m.fit(X[fit][:, cols], y[fit], eval_set=[(X[es][:, cols], y[es])], callbacks=[lgb.early_stopping(eng.PATIENCE, verbose=False)])
    return m.fit(X[fit][:, cols], y[fit])


def _used(m, h: int) -> int:
    return int(m.best_iteration_) if ES[h] and m.best_iteration_ else int(m.booster_.num_trees())


def _leaves(m, n: int) -> int:
    return int(sum(t["num_leaves"] for t in m.booster_.dump_model(num_iteration=n)["tree_info"]))


def fit_year(pr, X, y, Y: int, spec: dict, c: LCfg, seed: int) -> dict:
    """Один якорь (год Y): прогноз теста, прогноз блока ES (для K1p), метаданные модели."""
    fit, es, test = split_rows(pr, Y, spec)
    check_rows(pr, fit, es, Y)
    p, t0, cols = params(spec, c, seed, Y), time.perf_counter(), np.arange(X.shape[1])
    if c.topk is not None and c.topk < X.shape[1]:
        rows = sel_rows(pr, fit, es, Y)
        assert pr.loc[rows, "tp"].max() <= pd.Timestamp(Y - 2, 12, 31), "важность видит пары с t⁺ после якоря (утечка)"
        cols = top_k(importance(_train(X, y, fit, es, p, c.h, cols)), c.topk)
    m = _train(X, y, fit, es, p, c.h, cols)
    sec = round(time.perf_counter() - t0, 3)
    n = _used(m, c.h)
    if not ES[c.h]:
        assert m.booster_.num_trees() <= p["n_estimators"], "число деревьев больше заданного"
    pred = lambda idx: np.clip(np.exp(m.predict(X[idx][:, cols])), eng.EPS, None)
    tk = pr.loc[test, "ticker"].to_numpy()
    sb = test[tk == ("SBER" if "SBER" in tk else tk[0])]
    t1 = time.perf_counter()
    pred(sb)
    ps = round(time.perf_counter() - t1, 4)
    k2 = ["date", "ticker"]
    te = pr.loc[test, k2].assign(rv=pr.loc[test, "y"].to_numpy(), f=pred(test))
    ed = pr.loc[es, k2].assign(rv=pr.loc[es, "y"].to_numpy(), f_es=pred(es), step=Y)
    meta = {"year": Y, "n_fit": len(fit), "n_es": len(es), "n_test": len(test), "trees": n, "leaves": _leaves(m, n), "n_inputs": int(len(cols)), "cols": [int(i) for i in cols],
            "fit_sec": sec, "pred_sec_sber": ps, "max_tp_fit": str(pr.loc[fit, "tp"].max().date()), "num_leaves": int(p["num_leaves"])}
    return {"test": te, "es": ed, "meta": meta}


def series(c: LCfg, seed: int, stage: str) -> tuple:
    """(прогноз date, ticker, rv, f с КЛ базы; мета моделей). stage: dev (годы 2017–2021, матрица dev) | full (2017–2025, матрица full, HP шагов ≥ 2022 как у базы)."""
    scope = "dev" if stage == "dev" else "full"
    spec = spec_of(c.h, scope)
    feat = spec["feat"]
    pr, X, y, off, valid, cols = c2core.matrix2(c.h, feat, "ln", scope)
    assert valid.all() and not off.any(), "UPR10: цель ln без смещения"
    years = tuple(range(2017, 2022 if stage == "dev" else 2026))
    parts = [fit_year(pr, X, y, Y, spec, c, seed) for Y in years]
    fc = pd.concat([q["test"] for q in parts], ignore_index=True)
    if c.h == 1:  # КЛ базы: K1p по ES-остаткам шага Y−1 этого же ряда
        fc = post.apply_k("K1p", fc, pd.concat([q["es"] for q in parts], ignore_index=True))
    return fc, [q["meta"] for q in parts], [cols[i] for i in range(len(cols))]


def refuse_overwrite(paths) -> None:
    ex = [str(p) for p in paths if Path(p).exists()]
    if ex:
        raise SystemExit(f"ряд уже записан, перезапись запрещена (новая спецификация — новый id): {ex}")


def compute(c: LCfg, paths: list, stage: str, meta: dict) -> None:
    """Ряды по зёрнам `c.seeds` в `paths` (рядом — `.json` с мета); готовый ряд не перезаписывается; регистрацию проверяет вызывающий до вызова."""
    assert len(paths) == len(c.seeds) == 3, "UPR10: три зерна (№ 221 а)"
    refuse_overwrite(list(paths) + [Path(p).with_suffix(".json") for p in paths])
    Path(paths[0]).parent.mkdir(parents=True, exist_ok=True)
    for seed, p in zip(c.seeds, paths):
        fc, inf, names = series(c, seed, stage)
        assert np.isfinite(fc["f"]).all() and (fc["f"] > 0).all()
        info = {**meta, "cfg": asdict(c), "seed": seed, "stage": stage, "models": inf, "n_jobs": NJOBS, "features_all": names, "lightgbm": lgb.__version__, "data_sha": keys.data_sha(),
                "years": sorted({m["year"] for m in inf})}
        fc.to_parquet(Path(p).with_suffix(".tmp"))
        os.replace(Path(p).with_suffix(".tmp"), p)
        Path(p).with_suffix(".json").write_text(json.dumps(info, indent=1, sort_keys=True, default=str))


def write_av(paths: list, out: Path) -> None:
    """Геометрическое среднее зёрен (как `F3` / `F2f`): ряд для читателей версий; готовый не перезаписывается."""
    refuse_overwrite([out])
    c2final.geo([pd.read_parquet(p) for p in paths]).to_parquet(out)
