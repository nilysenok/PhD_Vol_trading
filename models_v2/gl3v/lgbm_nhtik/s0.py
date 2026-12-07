"""Чистая S0 (вариант S0-1: 214 признаков, dart, печатные настройки json горизонта) БЕЗ исключения 23 пар IRAO: dev-шаги h22 и h1. Тонкая обёртка вокруг `lgbm_s0.fit` (импорт, не правка).

Отличие от `fit.fit_step` — флаг `excl`: при excl = True обёртка делает то же, что `fit_step` (известный ответ: шаг 2017 seed 42 с исключением побитно равен сохранённому ряду S0-1),
при excl = False пары IRAO остаются в обучении (на оценку исключение не влияло и раньше). Потоков — 3 (`threads`; на 1 потоке результат тот же с точностью до порядка суммирования — см. известный ответ).
Ряды — `data/regen/gl3v_lgbm/nh/tik/s0/`, ключ (Д5) = код, вход, параметры, флаг; готовый шаг не перезаписывается. Только dev.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_s0 import fit as F
from models_v2.gl3v.t3 import core

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "data/regen/gl3v_lgbm/nh/tik/s0"
VARIANT = "S0-1"
THREADS = 3


def step(mat: tuple, h: int, Y: int, seed: int, excl: bool, threads: int = THREADS) -> dict:
    """Шаг (P-деление, t⁺ ≤ 31.12.(Y−2)): прогноз года Y (h22, h1) и мета. excl — исключить пары IRAO (`defekt`) из обучения."""
    pr, X, y, names = mat
    fit, _ = F.split_of(pr, Y, h, "P")
    n_def = int(pr.loc[fit, "defekt"].sum())
    if excl:
        fit = fit[~pr.loc[fit, "defekt"].to_numpy()]
    test = pr.index[pr["date"].dt.year.isin(F.test_years(Y, h, "P"))].to_numpy()
    F.check_window(pr, fit, test, Y, "P")
    p, t0 = F.params(h, seed, Y, threads), time.time()
    m = lgb.LGBMRegressor(**p).fit(X[fit], y[fit])
    f = np.clip(np.exp(m.predict(X[test])), core.EPS, None)
    te = pr.loc[test, ["date", "ticker"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=f)
    meta = {"variant": VARIANT, "h": h, "seed": seed, "year": Y, "excl": excl, "n_fit": len(fit), "n_defect_in_split": n_def, "n_test": len(test), "n_inputs": len(names),
            "max_tp_fit": str(pr.loc[fit, "tp"].max().date()), "wall_s": round(time.time() - t0, 2), "n_jobs": threads, "lightgbm": lgb.__version__}
    return {"test": te, "meta": meta}


def key_of(h: int, seed: int, Y: int, excl: bool, names: list, dsha: str) -> str:
    here = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    cfg = json.dumps({"h": h, "seed": seed, "Y": Y, "excl": excl, "names": names, "params": F.params(h, seed, Y, 1)}, sort_keys=True, default=str)
    return hashlib.sha256(f"{cfg}|{F.code_sha()}|{here}|{dsha}".encode()).hexdigest()


def path_of(h: int, seed: int, Y: int, key: str, ext: str, out: Path = OUT) -> Path:
    return Path(out) / f"{VARIANT}.h{h}.noexcl.s{seed}.y{Y}.{key[:12]}.{ext}"


def run(root, h: int, seeds=F.SEEDS, budget_s: float = 540.0, out: Path = OUT, mat=None, excl: bool = False) -> tuple:
    """Недостающие шаги (возобновляемо): (готово, всего, секунд)."""
    t0, mat = time.time(), mat or F.build_matrix(root, VARIANT, h)
    dsha, done, last, steps = F.data_sha(root), 0, 0.0, [(s, Y) for s in seeds for Y in F.YEARS]
    for s, Y in steps:
        key = key_of(h, s, Y, excl, mat[3], dsha)
        if path_of(h, s, Y, key, "parquet", out).exists():
            done += 1
            continue
        if time.time() - t0 + last > budget_s:
            continue
        t1, r = time.time(), step(mat, h, Y, s, excl)
        pq = path_of(h, s, Y, key, "parquet", out)
        Path(out).mkdir(parents=True, exist_ok=True)
        r["test"].to_parquet(pq.with_suffix(".tmp"))
        os.replace(pq.with_suffix(".tmp"), pq)
        path_of(h, s, Y, key, "json", out).write_text(json.dumps({**r["meta"], "key": key, "data_sha": dsha}, indent=1, default=float))
        last, done = time.time() - t1, done + 1
        print(f"S0-1 h{h} noexcl={not excl} seed={s} Y={Y} готов за {last:.0f} с", flush=True)
    return done, len(steps), time.time() - t0


def load(root, h: int, seeds=F.SEEDS, out: Path = OUT, excl: bool = False) -> dict:
    """{зерно: кадр date, ticker, rv, f} всех пяти лет; нет шага с текущим ключом — отказ; дата позже 31.12.2021 — отказ."""
    names, dsha, res = F.columns(root, VARIANT)[1], F.data_sha(root), {}
    for s in seeds:
        parts = []
        for Y in F.YEARS:
            pq = path_of(h, s, Y, key_of(h, s, Y, excl, names, dsha), "parquet", out)
            if not pq.exists():
                raise SystemExit(f"отказ: нет шага S0-1 h{h} без исключения seed={s} Y={Y}")
            parts.append(pd.read_parquet(pq))
        res[s] = pd.concat(parts, ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)
        if res[s]["date"].max() > pd.Timestamp("2021-12-31"):
            raise SystemExit("отказ: дата позже 31.12.2021")
    return res
