"""Обучение шагов H5-65 (объединение горизонтов) без правки закрытых пакетов; сохранение по шагам и возобновление.

Шаг = (конфигурация, зерно, якорь): модель якоря A и прогноз строк его годов (цепочка: 2 года) строкой с k = 5. Настройки GF175 (`gbm.lgb_params`, 175 деревьев × 8 листьев, потоков 2) не меняются
при 5-кратном числе строк; меняются только строки обучения (d × k, закрытие по t+k) и столбец k. Файлы и запись шага — `lgbm_h5b.train` (`<id>.h5.s<зерно>.a<якорь>.<ключ12>.parquet` + `.json`).
Ключ (Д5) = хэш кода, входов (панель, pit_v3, json h5, config, PARY.csv) и полной конфигурации; готовый шаг не перезаписывается.
Конфигурация с одним горизонтом k = 5 и без столбца k делает ровно то же, что `lgbm_h5c.fit.step` для GF175: побитно (проверка `--known`).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import NamedTuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import panel, train as T5
from models_v2.gl3v.lgbm_h5c import fit as F5C
from models_v2.gl3v.lgbm_h5l import fit as LF, target as LT
from models_v2.gl3v.lgbm_h5p import horizons, spec
from models_v2.gl3v.t3 import core, eng
from models_v2.gl3v.t3s3 import fit as f3
from models_v2.gl3v.t3s4 import fit as lf

HERE = Path(__file__).resolve().parent


def code_sha() -> str:
    h = hashlib.sha256(LF.code_sha().encode())
    for n in ("spec.py", "horizons.py", "fit.py"):
        h.update(hashlib.sha256((HERE / n).read_bytes()).hexdigest().encode())
    return h.hexdigest()


def key_of(cfg: spec.Config, seed: int, A: int, dsha: str, code: str | None = None) -> str:
    body = json.dumps({"cfg": cfg.__dict__, "seed": seed, "anchor": A, "n": T5.spec.N_TREES, "k": spec.PREDICT_K, "eps": core.EPS}, sort_keys=True, default=str)
    return hashlib.sha256(f"{body}|{code or code_sha()}|{dsha}".encode()).hexdigest()


class World(NamedTuple):
    P: pd.DataFrame  # панель dev
    pr: pd.DataFrame  # пары h5 (шкала О)
    X15: np.ndarray  # 15 входов GF175
    y: np.ndarray  # ln(RV + 1e-10) дня t+5
    hz: dict  # k → (ln(RV_{t+k} + EPS), дата t+k) по строкам pr


def world(paths, log: list | None = None) -> World:
    P = panel.build_panel(paths, log)
    pr, X15, y, _ = panel.build_matrix(P)
    ks = sorted({k for c in spec.CONFIGS.values() for k in c.horizons})
    hz = {k: LT.attach_window(pr, P, k, k) for k in ks}
    ok = np.isfinite(hz[5][0])
    if not (ok.all() and np.array_equal(hz[5][0][ok], y[ok])):
        raise SystemExit("отказ: цель горизонта 5 из `window_columns` не совпала с целью базы")
    return World(P, pr, X15, y, hz)


def test_years(A: int) -> list:
    """Годы dev, которые прогнозирует модель якоря A (цепочка: 2 года)."""
    return [Y for Y in spec.YEARS if f3.model_year(Y, T5.spec.REFIT) == A]


def train_stack(cfg: spec.Config, w: World, A: int, sp: dict) -> tuple:
    """(стек (d, k), граница обучения): строки d — обучение GF175 якоря A (P-деление, без маски IRAO — Т52); утверждения PIT."""
    _, es, _, _ = eng.make_split(w.pr, A, sp)
    fit, _ = F5C.fit_rows(w.pr, A, sp, np.zeros(len(w.pr), bool))
    edge = LT.edge_of(w.pr, es, A)
    st = horizons.stack(fit, w.hz, cfg.horizons, edge)
    bad = horizons.problems(st, edge, pd.Timestamp(min(test_years(A)), 1, 1))
    if bad:
        raise AssertionError(bad)
    return st, edge


def step(cfg: spec.Config, w: World, A: int, seed: int) -> dict:
    """Шаг (конфигурация, зерно, якорь): {'test': кадр date, ticker, rv, tp, f; 'meta'}."""
    pr, sp, t0 = w.pr, T5.gf_spec(), time.time()
    st, edge = train_stack(cfg, w, A, sp)
    m = lgb.LGBMRegressor(**F5C.params(sp, seed, A)).fit(horizons.train_matrix(w.X15, st, cfg.kcol), st.y)
    assert m.booster_.num_trees() == T5.spec.N_TREES, "число деревьев не равно заданному"
    parts = []
    for Y in test_years(A):
        te = pr.index[pr["date"].dt.year == Y].to_numpy()
        f = np.clip(np.exp(m.predict(horizons.predict_matrix(w.X15, te, cfg.kcol, spec.PREDICT_K))), core.EPS, None)
        parts.append(pr.loc[te, ["date", "ticker"]].assign(rv=pr.loc[te, "y"].to_numpy(), tp=pr.loc[te, "tp"].to_numpy(), f=f))
    df = pd.concat(parts, ignore_index=True)
    if not (np.isfinite(df["f"]).all() and (df["f"] > 0).all()):
        raise SystemExit(f"отказ: непригодный прогноз {cfg.id}, якорь {A}, зерно {seed}")
    meta = {"anchor": A, "seed": seed, "n_fit": int(len(st.idx)), "n_dropped_closure": int(st.dropped), "edge": str(edge.date()), "max_tp_target": str(pd.Timestamp(st.tp.max()).date()),
            "n_models": 1, "n_trees": T5.spec.N_TREES, "leaves": f3.leaves(m), "n_inputs": int(w.X15.shape[1]) + int(cfg.kcol), "horizons": list(cfg.horizons),
            "n_nan": int(np.isnan(w.X15).sum()), "fit_sec": round(time.time() - t0, 3), "n_jobs": lf.NJOBS, "lightgbm": lgb.__version__}
    return {"test": df, "meta": meta}


def run_config(cfg_id: str, paths, budget_s: float, out=spec.OUT, w: World | None = None) -> tuple:
    """Обучает недостающие шаги конфигурации в пределах бюджета: (готово, всего, секунд)."""
    if cfg_id not in spec.STORED:
        raise SystemExit(f"отказ: {cfg_id} не хранится (проверка обёртки или готовый ряд `lgbm_h5c`)")
    cfg, t0 = spec.CONFIGS[cfg_id], time.time()
    w = w or world(paths)
    dsha, code, done, last, total = LF.data_sha(paths), code_sha(), 0, 0.0, len(spec.SEEDS) * len(spec.ANCHORS)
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
    """(кадры зёрен date, ticker, rv, tp, f; мета шагов). B0 — готовый ряд `lgbm_h5c`. Нет шага с текущим ключом — отказ; дата или t⁺ позже границы dev — отказ."""
    if cfg_id in spec.BASES:
        return F5C.load_raw(cfg_id, paths)
    cfg, dsha, code, frames, metas = spec.CONFIGS[cfg_id], LF.data_sha(paths), code_sha(), [], []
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
    dsha, code, rows, total, stale = LF.data_sha(paths), code_sha(), [], 0, 0
    for cid in spec.STORED:
        cfg = spec.CONFIGS[cid]
        ks = [(s, A, key_of(cfg, s, A, dsha, code)) for s in spec.SEEDS for A in spec.ANCHORS]
        ok = [json.loads(T5.path_of(cid, s, A, k, "json", out).read_text()) for s, A, k in ks if T5.have(cid, s, A, k, out)]
        st = len(list(Path(out).glob(f"{cid}.h5.s*.a*.json"))) - len(ok) if Path(out).exists() else 0
        rows.append({"id": cid, "done": len(ok), "of": len(ks), "models": sum(m["n_models"] for m in ok), "stale": st, "fit_sec": round(sum(m["fit_sec"] for m in ok), 2)})
        total, stale = total + sum(m["n_models"] for m in ok), stale + st
    return rows, total, stale
