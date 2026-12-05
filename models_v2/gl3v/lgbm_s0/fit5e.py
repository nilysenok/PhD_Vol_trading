"""Лист В16-S0b: чувствительность h5 к окну — схема карточек E1 (DOPOLNENIE разд. 2а): окно якоря A — `fit.split_of(pr, A, 5, "P")` (t⁺ ≤ 31.12.(A−2), esy 1), как у S0 h22; прочее — как `fit5` (печатные 634 × 44, dart,
исключение пар IRAO, тест — годы A и A+1). Файлы `S0-N.h5.E.s<зерно>.a<якорь>.<ключ>.*`. `fit5.py` не правится (от его хэша зависят ключи основной схемы h5 и справочного прогона)."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_s0 import fit, fit5
from models_v2.gl3v.t3 import core

OUT, H, ANCH, CUT = fit.OUT, 5, fit.ANCHORS, fit.H22P.CUT


def code_sha() -> str:
    h = hashlib.sha256(fit5.code_sha().encode())
    h.update(hashlib.sha256(Path(__file__).read_bytes()).hexdigest().encode())
    return h.hexdigest()


def window(pr: pd.DataFrame, A: int) -> np.ndarray:
    """Строки обучения якоря A по схеме карточек: P, t⁺ ≤ 31.12.(A−2); проверки PIT как `fit.check_window`."""
    fi = fit.split_of(pr, A, H, "P")[0]
    fit.check_window(pr, fi, fit5.test_rows(pr, A), A, "P")
    return fi


def fit_step(variant: str, mat: tuple, A: int, seed: int) -> dict:
    pr, X, y, names = mat
    fi = window(pr, A)
    n_def = int(pr.loc[fi, "defekt"].sum())
    fi = fi[~pr.loc[fi, "defekt"].to_numpy()]
    te = fit5.test_rows(pr, A)
    p, t0 = fit.params(H, seed, A), time.time()
    m = lgb.LGBMRegressor(**p).fit(X[fi], y[fi])
    f = np.clip(np.exp(m.predict(X[te])), core.EPS, None)
    df = pr.loc[te, ["date", "ticker"]].assign(rv=pr.loc[te, "y"].to_numpy(), tp=pr.loc[te, "tp"].to_numpy(), f=f).reset_index(drop=True)
    meta = {"variant": variant, "h": H, "seed": seed, "anchor": A, "scheme": "P-esy1 (карточки)", "n_fit": len(fi), "n_defect_removed": n_def, "n_test": len(te), "n_inputs": len(names),
            "n_trees": int(m.booster_.num_trees()), "max_tp_fit": str(pr.loc[fi, "tp"].max().date()), "wall_s": round(time.time() - t0, 2), "lightgbm": lgb.__version__, "n_nonfinite": int((~np.isfinite(f)).sum())}
    return {"test": df, "meta": meta}


def key_of(variant: str, seed: int, A: int, names: list, dsha: str, code: str) -> str:
    cfg = json.dumps({"v": variant, "h": H, "seed": seed, "A": A, "scheme": "P-esy1", "excl": True, "names": names, "params": fit.params(H, seed, A, 1)}, sort_keys=True, default=str)
    return hashlib.sha256(f"{cfg}|{code}|{dsha}".encode()).hexdigest()


def path_of(variant: str, seed: int, A: int, key: str, ext: str = "parquet", out: Path = OUT) -> Path:
    return Path(out) / f"{variant}.h5.E.s{seed}.a{A}.{key[:12]}.{ext}"


def run(root, variant: str, seeds=fit.SEEDS, budget_s: float = 540.0, out: Path = OUT, audit: Path = fit.AUDIT) -> tuple:
    """Недостающие шаги в пределах бюджета (возобновляемо): (готово, всего, секунд)."""
    t0, mat = time.time(), fit.build_matrix(root, variant, H, None, audit)
    names, dsha, code = mat[3], fit.data_sha(root, audit), code_sha()
    done = 0
    for s in seeds:
        for A in ANCH:
            pq = path_of(variant, s, A, (key := key_of(variant, s, A, names, dsha, code)), "parquet", out)
            if pq.exists():
                done += 1
                continue
            if time.time() - t0 > budget_s:
                continue
            r = fit_step(variant, mat, A, s)
            Path(out).mkdir(parents=True, exist_ok=True)
            r["test"].to_parquet(pq.with_suffix(".tmp"))
            os.replace(pq.with_suffix(".tmp"), pq)
            path_of(variant, s, A, key, "json", out).write_text(json.dumps({**r["meta"], "key": key, "code_sha": code, "data_sha": dsha}, indent=1, ensure_ascii=False))
            done += 1
            print(f"{variant} h5 E1 seed={s} A={A} готов", flush=True)
    return done, len(seeds) * len(ANCH), time.time() - t0


def load_raw(root, variant: str, out: Path = OUT, audit: Path = fit.AUDIT) -> tuple:
    """([кадры зёрен date, ticker, rv, tp, f], мета); нет шага с текущим ключом — отказ."""
    _, names = fit.columns(root, variant, audit)
    dsha, code, frames, metas = fit.data_sha(root, audit), code_sha(), [], []
    for s in fit.SEEDS:
        parts = []
        for A in ANCH:
            key = key_of(variant, s, A, names, dsha, code)
            pq = path_of(variant, s, A, key, "parquet", out)
            if not pq.exists():
                raise SystemExit(f"отказ: нет шага {variant} h5 E1 seed={s} A={A} с текущим ключом — обучить командой --fit {variant} --h 5 --scheme E1")
            parts.append(pd.read_parquet(pq))
            metas.append(json.loads(path_of(variant, s, A, key, "json", out).read_text()))
        d = pd.concat(parts, ignore_index=True)
        if d["date"].max() > CUT or d["tp"].max() > CUT:
            raise SystemExit(f"отказ: ряд {variant} seed={s} содержит дату или t⁺ позже {CUT.date()}")
        frames.append(d.sort_values(["date", "ticker"]).reset_index(drop=True))
    return frames, metas
