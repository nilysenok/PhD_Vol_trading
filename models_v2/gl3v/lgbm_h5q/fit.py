"""Обучение шагов листа В23-H5LN: GF175 на входах в шкале ln (вторая база B0.L), он же с линейными листьями (H5-72) и контроль «чужая бумага» (H5-72.N); без правки закрытых пакетов.

Шаг = (конфигурация, зерно, якорь): модель якоря и прогноз строк его годов. Настройки — `lgbm_h5c.fit.params` (GF175: 175 деревьев × 8 листьев, потоков 2) + `cfg.extra`; строки обучения — как у базы
(`lgbm_h5c.fit.fit_rows`, без исключения IRAO). Входы: `ln_in` — построчное z = ln(max(x, 0) + 1e-6) по всем 15 входам (PIT, без статистик выборки); конфигурация с `ln=False` и без параметров = GF175 побитно (`--known`).
Контроль N: те же 15 признаков СОСЕДНЕЙ по алфавиту бумаги на ту же дату d (`lgbm_h5n.fit.foreign_matrix`), затем тоже ln. Мир, строки обучения, проверка параметров и предел прогноза — импортом из `lgbm_h5n.fit` (не правится).
Диапазон обучения: [lo, hi] ln-прогнозов модели на её строках обучения; число прогнозов оценки выше / ниже него — `n_out_hi` / `n_out_lo`. Потолок ln f ≤ Z_CLIP (взрыв линейной экстраполяции); срабатывания — `n_clipped_hi`.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import train as T5
from models_v2.gl3v.lgbm_h5c import fit as F5C
from models_v2.gl3v.lgbm_h5n import fit as FN
from models_v2.gl3v.lgbm_h5q import spec
from models_v2.gl3v.t3 import core
from models_v2.gl3v.t3s3 import fit as f3
from models_v2.gl3v.t3s4 import fit as lf

HERE = Path(__file__).resolve().parent
Z_CLIP = FN.Z_CLIP
world, data_sha = FN.world, FN.data_sha


def ln_in(X: np.ndarray) -> np.ndarray:
    """Построчное преобразование входов: ln(max(x, 0) + ε); отрицательное приравнено нулю, ε = 1e-6 (карточка H5-72)."""
    return np.log(np.maximum(X, 0.0) + spec.LN_EPS)


def code_sha() -> str:
    h = hashlib.sha256(FN.code_sha().encode())
    for n in ("spec.py", "fit.py"):
        h.update(hashlib.sha256((HERE / n).read_bytes()).hexdigest().encode())
    return h.hexdigest()


def key_of(cfg: spec.Config, seed: int, A: int, dsha: str, code: str | None = None) -> str:
    body = json.dumps({"cfg": cfg.__dict__, "seed": seed, "anchor": A, "n": T5.spec.N_TREES, "zclip": Z_CLIP, "eps": spec.LN_EPS}, sort_keys=True, default=str)
    return hashlib.sha256(f"{body}|{code or code_sha()}|{dsha}".encode()).hexdigest()


def inputs(cfg: spec.Config, w) -> np.ndarray:
    """Матрица входов конфигурации: свои (или соседа — контроль N), в шкале ln, если cfg.ln."""
    X = w.Xn if cfg.control else w.X15
    return ln_in(X) if cfg.ln else X


def params_for(cfg: spec.Config, sp: dict, seed: int, A: int) -> dict:
    """Параметры GF175 шага + новые параметры конфигурации."""
    return {**F5C.params(sp, seed, A), **dict(cfg.extra)}


def coef_stats(m) -> tuple:
    """(число листьев с коэффициентами, макс |β|, медиана |β| ненулевых) по дампу модели."""
    n, a, stack = 0, [], [t["tree_structure"] for t in m.booster_.dump_model()["tree_info"]]
    while stack:
        nd = stack.pop()
        if "leaf_index" in nd:
            c = nd.get("leaf_coeff") or []
            n += 1 if c else 0
            a += [abs(v) for v in c if v != 0]
        else:
            stack += [nd["left_child"], nd["right_child"]]
    return n, (max(a) if a else 0.0), (float(np.median(a)) if a else 0.0)


def forecast(m, X: np.ndarray, te: np.ndarray, rows: np.ndarray) -> tuple:
    """(f, число срезанных сверху, вне диапазона обучения выше, ниже): f = max(exp(min(z, Z_CLIP)), EPS); диапазон — min / max z на строках обучения."""
    z, zin = m.predict(X[te]), m.predict(X[rows])
    f = np.clip(np.exp(np.minimum(z, Z_CLIP)), core.EPS, None)
    return f, int((z > Z_CLIP).sum()), int((z > zin.max()).sum()), int((z < zin.min()).sum())


def step(cfg: spec.Config, w, A: int, seed: int, n_trees: int | None = None) -> dict:
    """Шаг (конфигурация, зерно, якорь): {'test': кадр date, ticker, rv, tp, f; 'meta'}. n_trees — только для тестов на малой синтетике."""
    pr, sp, t0 = w.pr, T5.gf_spec(), time.time()
    rows, removed = FN.train_rows(cfg, w, A, sp)
    p = params_for(cfg, sp, seed, A)
    if n_trees:
        p["n_estimators"] = n_trees
    X = inputs(cfg, w)
    m, parts, cnt = FN.fit_model(X, w.y, rows, p, cfg), [], np.zeros(3, int)
    for Y in spec.YEARS:
        if f3.model_year(Y, T5.spec.REFIT) != A:
            continue
        te = pr.index[pr["date"].dt.year == Y].to_numpy()
        assert not (cfg.control and w.miss[te].any()), "в оценке есть строка без значения соседа"
        f, *c = forecast(m, X, te, rows)
        cnt += c
        parts.append(pr.loc[te, ["date", "ticker"]].assign(rv=pr.loc[te, "y"].to_numpy(), tp=pr.loc[te, "tp"].to_numpy(), f=f))
    df = pd.concat(parts, ignore_index=True)
    if not (np.isfinite(df["f"]).all() and (df["f"] > 0).all()):
        raise SystemExit(f"отказ: непригодный прогноз {cfg.id}, якорь {A}, зерно {seed} (версия не определена)")
    nl, mx, med = coef_stats(m)
    meta = {"anchor": A, "seed": seed, "n_fit": int(len(rows)), "n_excluded": removed, "n_models": 1, "n_trees": int(m.booster_.num_trees()), "leaves": f3.leaves(m), "n_inputs": int(X.shape[1]),
            "max_tp_fit": str(pr.loc[rows, "tp"].max().date()), "n_nan": int(np.isnan(X).sum()), "n_linear_leaves": nl, "max_abs_coef": mx, "median_abs_coef": med, "n_clipped_hi": int(cnt[0]),
            "n_out_hi": int(cnt[1]), "n_out_lo": int(cnt[2]), "n_eval": int(len(df)), "n_extra": json.dumps(dict(cfg.extra)), "ln": cfg.ln, "fit_sec": round(time.time() - t0, 3), "n_jobs": lf.NJOBS,
            "lightgbm": lgb.__version__}
    return {"test": df, "meta": meta}


def run_config(cfg_id: str, paths, budget_s: float, out=spec.OUT, w=None) -> tuple:
    """Обучает недостающие шаги конфигурации в пределах бюджета: (готово, всего, секунд)."""
    if cfg_id not in spec.STORED:
        raise SystemExit(f"отказ: {cfg_id} не хранится (проверка пути или готовый ряд)")
    cfg, t0 = spec.CONFIGS[cfg_id], time.time()
    w = w or world(paths)
    dsha, code, done, last, total = data_sha(paths), code_sha(), 0, 0.0, len(spec.SEEDS) * len(spec.ANCHORS)
    for seed in spec.SEEDS:
        for A in spec.ANCHORS:
            key = key_of(cfg, seed, A, dsha, code)
            if T5.have(cfg_id, seed, A, key, out):
                done += 1
                continue
            if time.time() - t0 + last > budget_s:
                continue
            t1 = time.time()
            T5.save(step(cfg, w, A, seed), cfg_id, key, dsha, code, out)
            last, done = time.time() - t1, done + 1
            print(f"{cfg_id} seed={seed} anchor={A} готов за {last:.1f} с", flush=True)
    return done, total, time.time() - t0


def load_raw(cfg_id: str, paths, out=spec.OUT) -> tuple:
    """(кадры зёрен date, ticker, rv, tp, f; мета шагов). B0 — готовый ряд `lgbm_h5c`, B0.N — готовый ряд `lgbm_h5n`. Нет шага с текущим ключом — отказ; дата или t⁺ позже границы dev — отказ."""
    if cfg_id in spec.BASES:
        return F5C.load_raw(cfg_id, paths)
    if cfg_id == spec.REFERENCE:
        from models_v2.gl3v.lgbm_h5n import spec as SN
        return FN.load_raw(cfg_id, paths, SN.OUT)
    cfg, dsha, code, frames, metas = spec.CONFIGS[cfg_id], data_sha(paths), code_sha(), [], []
    for seed in spec.SEEDS:
        parts = []
        for A in spec.ANCHORS:
            key = key_of(cfg, seed, A, dsha, code)
            if not T5.have(cfg_id, seed, A, key, out):
                raise SystemExit(f"отказ: нет шага {cfg_id} seed={seed} якорь {A} с текущим ключом — обучить командой --fit {cfg_id}")
            parts.append(pd.read_parquet(T5.path_of(cfg_id, seed, A, key, "parquet", out)))
            metas.append(json.loads(T5.path_of(cfg_id, seed, A, key, "json", out).read_text()))
        d = pd.concat(parts, ignore_index=True)
        if d["date"].max() > spec.CUT or d["tp"].max() > spec.CUT:
            raise SystemExit(f"отказ: ряд {cfg_id} seed={seed} содержит дату или t⁺ позже {spec.CUT.date()}")
        frames.append(d[["date", "ticker", "rv", "tp", "f"]].sort_values(["date", "ticker"]).reset_index(drop=True))
    return frames, metas


def status(paths, out=spec.OUT) -> tuple:
    """(строки по конфигурациям, моделей бустинга готово, устаревших файлов)."""
    dsha, code, rows, total, stale = data_sha(paths), code_sha(), [], 0, 0
    for cid in spec.STORED:
        cfg = spec.CONFIGS[cid]
        ks = [(s, A, key_of(cfg, s, A, dsha, code)) for s in spec.SEEDS for A in spec.ANCHORS]
        ok = [json.loads(T5.path_of(cid, s, A, k, "json", out).read_text()) for s, A, k in ks if T5.have(cid, s, A, k, out)]
        st = len(list(Path(out).glob(f"{cid}.h5.s*.a*.json"))) - len(ok) if Path(out).exists() else 0
        rows.append({"id": cid, "done": len(ok), "of": len(ks), "models": sum(m["n_models"] for m in ok), "stale": st, "fit_sec": round(sum(m["fit_sec"] for m in ok), 2),
                     "linear_leaves": sum(m["n_linear_leaves"] for m in ok), "clipped_hi": sum(m["n_clipped_hi"] for m in ok), "out_hi": sum(m["n_out_hi"] for m in ok), "out_lo": sum(m["n_out_lo"] for m in ok)})
        total, stale = total + sum(m["n_models"] for m in ok), stale + st
    return rows, total, stale
