"""Лист В16-S0b: обучение S0 (dart, печатные 634 × 44) для h5 по схеме якорей GF175 (`lgbm_h5b`); только dev (t⁺ ≤ 31.12.2021).

Окно обучения якоря A — дословно GF175: `T5.gf_spec()` → `eng.make_split` (P-деление, esy 2: t⁺ ≤ 31.12.(A−3), короткое — как k = 1); модель якоря прогнозирует годы A и A+1 (`model_year(Y, 2)`).
Признаки, пары (шкала О), медиана, исключение пар IRAO — как в `fit.py` (его функции импортируются, файл не правится: от его хэша зависят ключи h22). Шаг — файл с ключом (Д5); готовый не перезаписывается.
Дополнительно `run_noexcl` — справочный прогон S0-0 h22 seed 42 схемой P БЕЗ исключения пар (разделить эффект P-деления и исключения; не кандидат).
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

from models_v2.gl3v.lgbm_h5b import train as T5
from models_v2.gl3v.lgbm_s0 import fit
from models_v2.gl3v.t3 import core, eng
from models_v2.gl3v.t3s3 import fit as f3

OUT = fit.OUT
H, REFIT, ANCH, YEARS5 = 5, 2, fit.ANCHORS, (2017, 2018, 2019, 2020, 2021)
CUT = fit.H22P.CUT


def code_sha() -> str:
    h = hashlib.sha256(fit.code_sha().encode())
    for q in (Path(__file__), Path(T5.__file__)):
        h.update(hashlib.sha256(q.read_bytes()).hexdigest().encode())
    h.update(T5.code_sha().encode())
    return h.hexdigest()


def window(pr: pd.DataFrame, A: int) -> np.ndarray:
    """Строки обучения якоря A — окно GF175: `eng.make_split(pr, A, gf_spec)`; те же утверждения, что `upr8.gbm.lgb_fit_model` (t⁺ ≤ 31.12.(A−1), ES-блок вне обучения)."""
    fit_i, es, _, _ = eng.make_split(pr, A, T5.gf_spec())
    assert pr.loc[fit_i, "tp"].max() <= pd.Timestamp(A - 1, 12, 31), "обучение с t⁺ после якоря (№ 228)"
    assert not np.intersect1d(fit_i, es).size, "блок ES не входит в обучение (№ 99)"
    return fit_i


def test_rows(pr: pd.DataFrame, A: int) -> np.ndarray:
    """Строки прогноза якоря A: годы Y ≤ 2021 с `model_year(Y, 2) == A`."""
    ys = [Y for Y in YEARS5 if f3.model_year(Y, REFIT) == A]
    return pr.index[pr["date"].dt.year.isin(ys)].to_numpy()


def fit_step(variant: str, mat: tuple, A: int, seed: int, excl: bool = True) -> dict:
    """Шаг (вариант, зерно, якорь): {'test': кадр date, ticker, rv, tp, f; 'meta'}; задетые пары IRAO — из обучения (excl), не из оценки."""
    pr, X, y, names = mat
    fi = window(pr, A)
    n_def = int(pr.loc[fi, "defekt"].sum()) if excl else 0
    if excl:
        fi = fi[~pr.loc[fi, "defekt"].to_numpy()]
    te = test_rows(pr, A)
    if np.intersect1d(fi, te).size or pr.loc[te, "tp"].max() > CUT:
        raise ValueError(f"якорь {A}: обучение пересекается с тестом или тест позже 31.12.2021")
    p, t0 = fit.params(H, seed, A), time.time()
    m = lgb.LGBMRegressor(**p).fit(X[fi], y[fi])
    f = np.clip(np.exp(m.predict(X[te])), core.EPS, None)
    df = pr.loc[te, ["date", "ticker"]].assign(rv=pr.loc[te, "y"].to_numpy(), tp=pr.loc[te, "tp"].to_numpy(), f=f).reset_index(drop=True)
    meta = {"variant": variant, "h": H, "seed": seed, "anchor": A, "scheme": "GF175-P-esy2", "n_fit": len(fi), "n_defect_removed": n_def, "n_test": len(te), "n_inputs": len(names), "n_trees": int(m.booster_.num_trees()),
            "max_tp_fit": str(pr.loc[fi, "tp"].max().date()), "wall_s": round(time.time() - t0, 2), "lightgbm": lgb.__version__, "n_jobs": int(p["n_jobs"]), "n_nonfinite": int((~np.isfinite(f)).sum())}
    return {"test": df, "meta": meta}


def key_of(variant: str, seed: int, A: int, names: list, dsha: str, code: str) -> str:
    cfg = json.dumps({"v": variant, "h": H, "seed": seed, "A": A, "scheme": "GF175-P-esy2", "excl": True, "names": names, "params": fit.params(H, seed, A, 1)}, sort_keys=True, default=str)
    return hashlib.sha256(f"{cfg}|{code}|{dsha}".encode()).hexdigest()


def path_of(variant: str, seed: int, A: int, key: str, ext: str = "parquet", out: Path = OUT) -> Path:
    return Path(out) / f"{variant}.h5.G.s{seed}.a{A}.{key[:12]}.{ext}"


def run(root, variant: str, seeds=fit.SEEDS, budget_s: float = 540.0, out: Path = OUT, mat=None, audit: Path = fit.AUDIT) -> tuple:
    """Обучает недостающие шаги в пределах бюджета (возобновляемо): (готово, всего, секунд)."""
    t0, mat = time.time(), mat or fit.build_matrix(root, variant, H, None, audit)
    names, dsha, code = mat[3], fit.data_sha(root, audit), code_sha()
    done, last = 0, 0.0
    for s in seeds:
        for A in ANCH:
            key = key_of(variant, s, A, names, dsha, code)
            pq = path_of(variant, s, A, key, "parquet", out)
            if pq.exists():
                done += 1
                continue
            if time.time() - t0 + last > budget_s:
                continue
            t1, r = time.time(), fit_step(variant, mat, A, s)
            Path(out).mkdir(parents=True, exist_ok=True)
            r["test"].to_parquet(pq.with_suffix(".tmp"))
            os.replace(pq.with_suffix(".tmp"), pq)
            path_of(variant, s, A, key, "json", out).write_text(json.dumps({**r["meta"], "key": key, "code_sha": code, "data_sha": dsha}, indent=1, ensure_ascii=False))
            last, done = time.time() - t1, done + 1
            print(f"{variant} h5 seed={s} A={A} готов за {last:.0f} с", flush=True)
    return done, len(seeds) * len(ANCH), time.time() - t0


def load_raw(root, variant: str, out: Path = OUT, audit: Path = fit.AUDIT) -> tuple:
    """([кадры зёрен date, ticker, rv, tp, f], мета шагов); нет шага с текущим ключом — отказ."""
    _, names = fit.columns(root, variant, audit)
    dsha, code, frames, metas = fit.data_sha(root, audit), code_sha(), [], []
    for s in fit.SEEDS:
        parts = []
        for A in ANCH:
            key = key_of(variant, s, A, names, dsha, code)
            pq = path_of(variant, s, A, key, "parquet", out)
            if not pq.exists():
                raise SystemExit(f"отказ: нет шага {variant} h5 seed={s} A={A} с текущим ключом — обучить командой --fit {variant} --h 5")
            parts.append(pd.read_parquet(pq))
            metas.append(json.loads(path_of(variant, s, A, key, "json", out).read_text()))
        d = pd.concat(parts, ignore_index=True)
        if d["date"].max() > CUT or d["tp"].max() > CUT:
            raise SystemExit(f"отказ: ряд {variant} seed={s} содержит дату или t⁺ позже {CUT.date()}")
        frames.append(d.sort_values(["date", "ticker"]).reset_index(drop=True))
    return frames, metas


def noexcl_path(names: list, dsha: str, code: str, Y: int, out: Path = OUT) -> Path:
    key = hashlib.sha256(f"noexcl|{fit.key_of('S0-0', 22, 42, Y, 'P', names, dsha, code)}".encode()).hexdigest()
    return Path(out) / f"S0-0.h22.PN.s42.y{Y}.{key[:12]}.parquet"


def load_noexcl(root, out: Path = OUT, audit: Path = fit.AUDIT) -> pd.DataFrame | None:
    """Ряд справочного прогона (P без исключения, seed 42, 2017–2021) или None, если не все 5 шагов готовы."""
    _, names = fit.columns(root, "S0-0", audit)
    ps = [noexcl_path(names, fit.data_sha(root, audit), code_sha(), Y, out) for Y in fit.YEARS]
    return pd.concat([pd.read_parquet(p) for p in ps], ignore_index=True) if all(p.exists() for p in ps) else None


def run_noexcl(root, budget_s: float = 540.0, out: Path = OUT, audit: Path = fit.AUDIT) -> tuple:
    """Справочный прогон S0-0 h22 seed 42, схема P без исключения пар IRAO (5 шагов): файлы `S0-0.h22.PN.s42.yY.*`; возобновляемо."""
    t0 = time.time()
    mat = fit.build_matrix(root, "S0-0", 22, None, audit)
    names, dsha, code = mat[3], fit.data_sha(root, audit), code_sha()
    done = 0
    for Y in fit.YEARS:
        pq = noexcl_path(names, dsha, code, Y, out)
        key = pq.name.split(".")[-2]
        if pq.exists():
            done += 1
            continue
        if time.time() - t0 > budget_s:
            continue
        r = _step_p_noexcl(mat, Y)
        r["test"].to_parquet(pq.with_suffix(".tmp"))
        os.replace(pq.with_suffix(".tmp"), pq)
        pq.with_suffix(".json").write_text(json.dumps({**r["meta"], "key": key, "code_sha": code, "data_sha": dsha}, indent=1, ensure_ascii=False))
        done += 1
        print(f"S0-0 h22 PN seed=42 Y={Y} готов", flush=True)
    return done, len(fit.YEARS), time.time() - t0


def _step_p_noexcl(mat: tuple, Y: int) -> dict:
    """Шаг h22 схемой P как `fit.fit_step`, но обучающие строки — все (пары дефекта не снимаются)."""
    pr, X, y, names = mat
    fi, _ = fit.split_of(pr, Y, 22, "P")
    te = pr.index[pr["date"].dt.year == Y].to_numpy()
    fit.check_window(pr, fi, te, Y, "P")
    t0 = time.time()
    m = lgb.LGBMRegressor(**fit.params(22, 42, Y)).fit(X[fi], y[fi])
    f = np.clip(np.exp(m.predict(X[te])), core.EPS, None)
    te_df = pr.loc[te, ["date", "ticker"]].assign(rv=pr.loc[te, "y"].to_numpy(), f=f)
    return {"test": te_df, "meta": {"variant": "S0-0", "h": 22, "seed": 42, "year": Y, "scheme": "P-noexcl", "n_fit": len(fi), "n_defect_removed": 0, "n_test": len(te), "n_inputs": len(names),
                                    "n_trees": int(m.booster_.num_trees()), "wall_s": round(time.time() - t0, 2)}}
