"""Обучение шагов листа: цепочка GF175 с другой целью / потерей (H5-62, H5-63) и TR (H5-64), без правки закрытых пакетов.

Шаг = (конфигурация, зерно, якорь): модель якоря и прогноз строк его годов (цепочка: 2 года; TR: год Y = якорь). Настройки GF175 (`gbm.lgb_params`, 175 деревьев × 8 листьев, потоков 2);
меняются только строки обучения, цель и потеря — по карточкам. Файлы и запись шага — `lgbm_h5b.train` (`<id>.h5.s<зерно>.a<якорь>.<ключ12>.parquet` + `.json`).
Ключ (Д5) = хэш кода, входов (панель, pit_v3, json h5, config, PARY.csv) и полной конфигурации; готовый шаг не перезаписывается.
Без цели-окна и без исключения IRAO шаг цепочки = `lgbm_h5c.fit.step` побитно (проверка `--known`).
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
from models_v2.gl3v.lgbm_h5c import fit as F5C, inputs as I5C
from models_v2.gl3v.lgbm_h5l import spec, target
from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3s3 import fit as f3
from models_v2.gl3v.t3s4 import fit as lf

HERE = Path(__file__).resolve().parent


def code_sha() -> str:
    h = hashlib.sha256(F5C.code_sha().encode())
    for n in ("spec.py", "target.py", "fit.py"):
        h.update(hashlib.sha256((HERE / n).read_bytes()).hexdigest().encode())
    return h.hexdigest()


def data_sha(paths) -> str:
    """Д5: панель, pit_v3, json h5, config (`panel.data_sha`) + PARY.csv (маска IRAO)."""
    h = hashlib.sha256(panel.data_sha(paths).encode())
    h.update(hashlib.sha256(Path(I5C.spec.DEFECT).read_bytes()).hexdigest().encode())
    return h.hexdigest()


def key_of(cfg: spec.Config, seed: int, A: int, dsha: str, code: str | None = None) -> str:
    body = json.dumps({"cfg": cfg.__dict__, "seed": seed, "anchor": A, "n": T5.spec.N_TREES, "mds": spec.MAX_DELTA_STEP, "eps": target.EPS}, sort_keys=True, default=str)
    return hashlib.sha256(f"{body}|{code or code_sha()}|{dsha}".encode()).hexdigest()


class World(NamedTuple):
    P: pd.DataFrame  # панель dev
    pr: pd.DataFrame  # пары h5 (шкала О)
    X15: np.ndarray  # 15 входов GF175
    y: np.ndarray  # ln(RV + 1e-10) дня t+5
    win: dict  # окно (lo, hi) → (yw, tpw): цель окна и дата конца окна по строкам pr
    excl: np.ndarray  # маска задетых пар IRAO (строки pr)


def world(paths, log: list | None = None) -> World:
    P = panel.build_panel(paths, log)
    pr, X15, y, _ = panel.build_matrix(P)
    win = {w: target.attach_window(pr, P, *w) for w in spec.WINDOWS}
    return World(P, pr, X15, y, win, I5C.defect_mask(pr, I5C.defect_pairs(log)))


def train_rows(cfg: spec.Config, w: World, A: int, sp: dict) -> tuple:
    """(строки обучения, сведения): цепочка — обучение GF175 якоря A, минус пары IRAO (excl), минус строки с незакрытым окном цели (win); TR — все пары t⁺ ≤ 31.12.(A−1−skip). Утверждения PIT."""
    pr = w.pr
    if cfg.kind == "tr":
        rows = target.tr_rows(pr, A, cfg.skip)
        bad = target.tr_problems(pr, rows, A, cfg.skip)
        if bad:
            raise AssertionError(bad)
        return rows, {"n_excluded": 0, "n_window_dropped": 0, "edge": pd.Timestamp(A - 1 - cfg.skip, 12, 31)}
    _, es, _, _ = eng.make_split(w.pr, A, sp)
    rows, removed = F5C.fit_rows(pr, A, sp, w.excl if cfg.excl else np.zeros(len(pr), bool))
    edge, dropped = target.edge_of(pr, es, A), 0
    if cfg.win:
        yw, tpw = w.win[cfg.win]
        rows, dropped = target.window_rows(rows, yw, tpw, edge)
        bad = target.closure_problems(rows, tpw, edge)
        if bad:
            raise AssertionError(bad)
    return rows, {"n_excluded": removed, "n_window_dropped": dropped, "edge": edge}


def fit_predict(cfg: spec.Config, w: World, rows: np.ndarray, p: dict) -> tuple:
    """(функция прогноза f(te) > 0, модель, сведения): ln — L2 на ln-цели (RV(t+5) или окно), gamma — gamma-лог-связь на RV с init_score = ln среднего RV строк, l2 — L2 на RV / s."""
    X, rv, info = w.X15, w.pr["y"].to_numpy(float), {"n_clipped": 0}
    if cfg.loss == "ln":
        yt = w.y if cfg.win is None else w.win[cfg.win][0]
        m = lgb.LGBMRegressor(**p).fit(X[rows], yt[rows])
        pred = lambda te: F5C.predict(m, X, te)  # noqa: E731
    elif cfg.loss == "gamma":
        c = float(np.log(rv[rows].mean()))
        m = lgb.LGBMRegressor(**{**p, "objective": "gamma", "max_delta_step": spec.MAX_DELTA_STEP}).fit(X[rows], rv[rows] + target.EPS, init_score=np.full(len(rows), c))
        info["init_score"] = c
        pred = lambda te: np.clip(np.exp(m.predict(X[te], raw_score=True) + c), target.EPS, None)  # noqa: E731
    else:
        s = float(rv[rows].mean())
        m = lgb.LGBMRegressor(**p).fit(X[rows], rv[rows] / s)
        info["scale"] = s
        pred = lambda te: np.clip(s * m.predict(X[te]), target.EPS, None)  # noqa: E731
    assert m.booster_.num_trees() == T5.spec.N_TREES, "число деревьев не равно заданному"
    return pred, m, info


def test_years(cfg: spec.Config, A: int) -> list:
    """Годы, которые прогнозирует модель якоря: цепочка — по `model_year` (2 года), TR — год A."""
    return [Y for Y in spec.YEARS if (Y == A if cfg.kind == "tr" else f3.model_year(Y, T5.spec.REFIT) == A)]


def step(cfg: spec.Config, w: World, A: int, seed: int) -> dict:
    """Шаг (конфигурация, зерно, якорь): {'test': кадр date, ticker, rv, tp, f; 'meta'}."""
    pr, sp, t0 = w.pr, T5.gf_spec(), time.time()
    rows, info = train_rows(cfg, w, A, sp)
    pred, m, extra = fit_predict(cfg, w, rows, F5C.params(sp, seed, A))
    parts = []
    for Y in test_years(cfg, A):
        te = pr.index[pr["date"].dt.year == Y].to_numpy()
        parts.append(pr.loc[te, ["date", "ticker"]].assign(rv=pr.loc[te, "y"].to_numpy(), tp=pr.loc[te, "tp"].to_numpy(), f=pred(te)))
    df = pd.concat(parts, ignore_index=True)
    if not (np.isfinite(df["f"]).all() and (df["f"] > 0).all()):
        raise SystemExit(f"отказ: непригодный прогноз {cfg.id}, якорь {A}, зерно {seed}")
    extra["n_clipped"] = int((df["f"] <= 1.0001 * target.EPS).sum())
    meta = {"anchor": A, "seed": seed, "n_fit": int(len(rows)), "n_excluded": info["n_excluded"], "n_window_dropped": info["n_window_dropped"], "edge": str(info["edge"].date()), "n_models": 1,
            "n_trees": T5.spec.N_TREES, "leaves": f3.leaves(m), "n_inputs": int(w.X15.shape[1]), "max_tp_fit": str(pr.loc[rows, "tp"].max().date()), "n_nan": int(np.isnan(w.X15).sum()),
            "fit_sec": round(time.time() - t0, 3), "n_jobs": lf.NJOBS, "lightgbm": lgb.__version__, **extra}
    return {"test": df, "meta": meta}


def run_config(cfg_id: str, paths, budget_s: float, out=spec.OUT, w: World | None = None) -> tuple:
    """Обучает недостающие шаги конфигурации в пределах бюджета: (готово, всего, секунд)."""
    if cfg_id not in spec.STORED:
        raise SystemExit(f"отказ: {cfg_id} не хранится (проверка обёртки или готовый ряд `lgbm_h5c`)")
    cfg, t0 = spec.CONFIGS[cfg_id], time.time()
    w = w or world(paths)
    dsha, code, done, last, total = data_sha(paths), code_sha(), 0, 0.0, len(spec.SEEDS) * len(spec.anchors_of(cfg))
    for seed in spec.SEEDS:
        for A in spec.anchors_of(cfg):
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
    """(кадры зёрен date, ticker, rv, tp, f; мета шагов). B0 / B0X — готовые ряды `lgbm_h5c`. Нет шага с текущим ключом — отказ; дата или t⁺ позже границы dev — отказ."""
    if cfg_id in spec.BASES:
        return F5C.load_raw(cfg_id, paths)
    cfg, dsha, code, frames, metas = spec.CONFIGS[cfg_id], data_sha(paths), code_sha(), [], []
    for seed in spec.SEEDS:
        parts = []
        for A in spec.anchors_of(cfg):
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
        ks = [(s, A, key_of(cfg, s, A, dsha, code)) for s in spec.SEEDS for A in spec.anchors_of(cfg)]
        ok = [json.loads(T5.path_of(cid, s, A, k, "json", out).read_text()) for s, A, k in ks if T5.have(cid, s, A, k, out)]
        st = len(list(Path(out).glob(f"{cid}.h5.s*.a*.json"))) - len(ok) if Path(out).exists() else 0
        rows.append({"id": cid, "done": len(ok), "of": len(ks), "models": sum(m["n_models"] for m in ok), "stale": st, "fit_sec": round(sum(m["fit_sec"] for m in ok), 2)})
        total, stale = total + sum(m["n_models"] for m in ok), stale + st
    return rows, total, stale
