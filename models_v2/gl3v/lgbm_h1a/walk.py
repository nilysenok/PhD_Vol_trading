"""Проход dev базы F2f (= `T3c2.RG4` + K1p, спецификация `chain_h1.json`) с дополнительными столбцами признаков.

Закрытые модули только импортируются: `t3.c2core.fit_one` (обучение шага, ES-блок — год Y−1), `t3.eng.make_split`, `t3.post.apply_k('K1p')`.
Гиперпараметры, остановка, K1p — без изменений; потоки LightGBM — `threads` (≤ 3), в ключ не входят (детерминизм: ряд побитно тот же).
Ряд: `data/regen/gl3v_lgbm/h1a/<cfg>.s<seed>.parquet` + `.json` (ключ = спецификация, столбцы, хэш признаков, лаг, код, данные).
Готовый ряд с тем же ключом не пересчитывается; с иным — отказ (Д5).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h1a import feats, guard, shift
from models_v2.gl3v.t3 import c2core, core, eng, keys, post

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data/regen/gl3v_lgbm/h1a"
CH1 = ROOT / "docs/otchety/gl3v/T3/C2/chain_h1.json"
SEEDS = (42, 43, 44)
_MY = [Path(__file__).with_name(n) for n in ("walk.py", "feats.py", "vol.py", "rng.py", "shift.py", "guard.py")]


def spec() -> dict:
    return json.loads(CH1.read_text())["spec"]


def code_sha() -> str:
    return eng.code_sha(*_MY, c2core.__file__, eng.__file__, core.__file__, post.__file__)


def use_root(ext: Path) -> None:
    """features_pit_v3 читается из `ext` (в этой копии его нет); влияет и на ключ данных."""
    data.FEATURES_PIT_V3 = Path(ext) / "data/regen/features_pit_v3.parquet"


def inputs(ext: Path = guard.EXT):
    """(pr, X, y, off, valid, cols) h = 1, dev."""
    use_root(ext)
    r = c2core.matrix2(1, spec()["feat"], "ln", "dev")
    pr = r[0]
    guard.check_dates(pr, ("date", "tp"))
    return r


def split_problems(pr: pd.DataFrame, fit, es, test, Y: int) -> list:
    """Блок остановки не в обучении (№ 99); пары по t⁺, а не по d (№ 142); тест — год Y."""
    bad, tp, dt = [], pr["tp"], pr["date"]
    if set(fit) & set(es):
        bad.append("ES-блок пересекается с обучением (№ 99)")
    if len(fit) and tp[fit].max() > pd.Timestamp(Y - 2, 12, 31):
        bad.append("обучение: пара с t⁺ позже 31.12.(Y−2) (№ 142)")
    if len(es) and tp[es].max() > pd.Timestamp(Y - 1, 12, 31):
        bad.append("ES-блок: пара с t⁺ позже 31.12.(Y−1)")
    if dt[test].min() < pd.Timestamp(Y, 1, 1) or dt[test].max() > pd.Timestamp(Y, 12, 31):
        bad.append("тест вне года Y")
    return bad


def key_of(cfg: str, seed: int, names: list, lag, fp: str) -> str:
    body = {"cfg": cfg, "spec": spec(), "h": 1, "seed": seed, "cols": list(names), "lag": lag, "features": fp,
            "k": "K1p", "code": code_sha(), "data": keys.data_sha()}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def fit_steps(inp, X2: np.ndarray, seed: int, threads: int, years=guard.YEARS) -> tuple:
    pr, _, y, off, valid, _ = inp
    sp = spec()
    parts = []
    for Y in guard.check_years(years):
        fit, es, test, _ = eng.make_split(pr, Y, sp)
        bad = split_problems(pr, fit, es, test, Y)
        if bad:
            raise guard.DevError(f"шаг {Y}: {bad}")
        parts.append(c2core.fit_one(pr, X2, y, off, valid, Y, {**sp, "hp": {"n_jobs": threads}}, 1, seed))
    fc = pd.concat([q["test"] for q in parts], ignore_index=True)
    es_df = pd.concat([q["es"] for q in parts], ignore_index=True)
    guard.check_dates(fc)
    return post.apply_k("K1p", fc, es_df), [q["meta"] for q in parts]


def build_matrix(inp, F: pd.DataFrame, names: list, lag=None) -> np.ndarray:
    pr, X = inp[0], inp[1]
    if not names:
        return X
    Z = feats.attach(pr, F, names)
    if lag is not None:
        Z = shift.cyclic_shift(pr, Z, int(lag))
    return np.hstack([X, Z])


def series_path(cfg: str, seed: int) -> Path:
    return OUT / f"{cfg}.s{seed}.parquet"


def run_series(cfg: str, seed: int, names: list, F=None, lag=None, threads: int = 3, ext: Path = guard.EXT) -> str:
    """Один ряд (5 обучений). Возвращает 'done' или 'cached'; ключ другой при готовом файле — FileExistsError."""
    use_root(ext)
    F = F if F is not None else pd.read_parquet(OUT / "FEATURES.parquet")
    key = key_of(cfg, seed, names, lag, feats.fingerprint(F, names) if names else "none")
    pq, js = series_path(cfg, seed), series_path(cfg, seed).with_suffix(".json")
    if pq.exists():
        if json.loads(js.read_text())["key"] != key:
            raise FileExistsError(f"{pq.name}: ряд другой спецификации/кода, перезапись отказана")
        return "cached"
    inp = inputs(ext)
    t0 = time.time()
    fc, meta = fit_steps(inp, build_matrix(inp, F, names, lag), seed, threads)
    OUT.mkdir(parents=True, exist_ok=True)
    fc.to_parquet(pq)
    js.write_text(json.dumps({"cfg": cfg, "seed": seed, "cols": names, "lag": lag, "key": key, "code_sha": code_sha(), "steps": meta,
                              "wall_s": time.time() - t0, "t_plus_max": str(inp[0]["tp"].max().date())}, indent=1, default=float))
    journal(cfg, seed, lag, len(meta), time.time() - t0, key)
    return "done"


def journal(cfg, seed, lag, n, wall, key) -> None:
    """Журнал обучений (только дополняется)."""
    p = OUT / "JOURNAL.csv"
    new = not p.exists()
    with p.open("a") as f:
        if new:
            f.write("time,cfg,seed,lag,n_trainings,wall_s,key\n")
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{cfg},{seed},{'' if lag is None else lag},{n},{wall:.1f},{key[:16]}\n")
