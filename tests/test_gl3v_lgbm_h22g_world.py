"""Лист В6-H22G: синтетический мир 2014–2026 в tmp_path: панель RV, ряды F3 (dev и full), NOES / M22 (dev), MON full (`T4K3.MON.full…`), календарь и проверенные dev-ряды от `lgbm_h22a` / `lgbm_h22c`.

ln RV(i,t) = mu_i + a_t + 0,35·e − 8; рынок a_t — блуждание + всплески (+1,6 на 40 сессий: два в dev, два после 2021) + четверги +0,4. Прогноз знает рынок с удержанием всплеска ещё на 40 сессий
(слой «потолок» помогает, режим «затухание» включается) и не знает четверговую надбавку (слой «календарь» помогает). Ряд full содержит строки с датой ≥ 2026-03-02 (читать их нельзя).
"""
from __future__ import annotations

import atexit
import dataclasses
import functools
import hashlib
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import test_gl3v_lgbm_h22f_world as TF
from models_v2.gl3v.lgbm_h22a import load
from models_v2.gl3v.lgbm_h22c import ryady
from models_v2.gl3v.lgbm_h22c.env import Env
from models_v2.gl3v.lgbm_h22g import window as W

DATES, T, N, H = TF.DATES, TF.T, TF.N, TF.H
SPIKES = (1000, 1500, 2200, 2700)
THU = (DATES.dayofweek == 3)


def arrays(seed: int = 0, corrupt_from: int | None = None) -> tuple:
    rng = np.random.default_rng(seed)
    mu = rng.normal(0, 0.5, N)
    a = np.cumsum(rng.normal(0, 0.03, T)) * 0.5
    for s in SPIKES:
        a[s:s + 40] += 1.6
    a = a + 0.4 * THU
    rv = np.exp(mu[None, :] + a[:, None] + 0.35 * rng.normal(size=(T, N)) - 8.0)
    if corrupt_from is not None:
        rv[corrupt_from:] *= 7.0
    return rv, a, mu


def forecast(a: np.ndarray, mu: np.ndarray, seed: int) -> np.ndarray:
    hold = a - 0.4 * THU
    for s in SPIKES:
        hold[s + 40:s + 80] += 1.6
    return hold[:, None] + 0.3 * mu[None, :] - 8.25 + 0.15 * np.random.default_rng(100 + seed).normal(size=(T, N))


def third_thursdays() -> pd.DatetimeIndex:
    return pd.DatetimeIndex(DATES[THU & (DATES.day >= 15) & (DATES.day <= 21) & np.isin(DATES.month, [3, 6, 9, 12])])


def write_calendar(root: Path, days=None) -> None:
    (root / "data/calendar").mkdir(parents=True, exist_ok=True)
    days = DATES if days is None else days
    pd.DataFrame({"date": pd.DatetimeIndex(days).strftime("%Y-%m-%d")}).to_csv(root / W.CAL_DAYS, index=False)
    e = third_thursdays()
    pd.DataFrame({"date": e.strftime("%Y-%m-%d"), "event": "q", "type": "план", "known_from": e.year.astype(str) + "-01-01", "known_to": ""}).to_csv(root / W.CAL_EXPS, index=False)


def write_world(root: Path, seed: int = 0, corrupt_from: int | None = None) -> Path:
    """Панель, F3 (dev + full), NOES / M22 / S10av (dev), MON full (T4), календарь. Прогнозы — от чистого мира (не зависят от порчи RV)."""
    _, a, mu = arrays(seed)
    P = TF.panel_frame(arrays(seed, corrupt_from)[0])
    (root / "moex_volatility/data/features").mkdir(parents=True, exist_ok=True)
    (root / load.T3).mkdir(parents=True, exist_ok=True)
    (root / "data/regen/gl3v/T4").mkdir(parents=True, exist_ok=True)
    P.to_parquet(root / load.PANEL, index=False)
    noes = {s: forecast(a, mu, s) for s in load.SEEDS}
    out = {"T3c3.F3.h22.s0": np.mean(list(noes.values()), axis=0), "T3c7.S10av.h22.s0": np.mean(list(noes.values()) + [forecast(a, mu, 9)], axis=0)}
    for s in load.SEEDS:
        out[f"T3c3.NOES.h22.s{s}"], out[f"T3c11.M22.h22.s{s}"] = noes[s], noes[s] + 0.2
    idx = np.arange(TF.FIRST, T)
    for name, lf in out.items():
        full = TF.series_frame(P, lf, idx)
        full[full["tp"] <= W.CUT_DEV].drop(columns="tp").to_parquet(root / load.T3 / f"{name}.parquet", index=False)
        if name == "T3c3.F3.h22.s0":
            full.drop(columns="tp").to_parquet(root / W.FULL.series_rel, index=False)
    for s in load.SEEDS:
        TF.series_frame(P, noes[s] + 0.2, idx).drop(columns="tp").to_parquet(root / W.mon_rel(W.FULL, s), index=False)
    write_calendar(root)
    return root


def sha_pins(root: Path) -> dict:
    return {s: hashlib.sha256((root / W.mon_rel(W.FULL, s)).read_bytes()).hexdigest() for s in load.SEEDS}


def write_refs(root: Path, ref_root: Path) -> None:
    """Проверенные dev-ряды кандидатов — РЕАЛЬНЫМ кодом `lgbm_h22c` (`Env`, `ryady`) на dev-мире: образец для побитной сверки."""
    e = Env(root, eq=False)
    S, par = ryady.base_series(e)
    S["CAP"] = e.cap(S["S3"])[0]
    ryady.s4_series(e, S, par, True)
    old = ryady.ENS
    ryady.ENS = {"MON": ("mon", 0.5)}
    try:
        ryady.ens_series(e, S, True)
    finally:
        ryady.ENS = old
    for name, d, fn in (("S3", "h22a", "F3_S3.h22.dev.parquet"), ("CAP", "h22c", "CAP.h22.dev.parquet"), ("S4", "h22c", "S4.h22.dev.parquet"), ("MON.ALL", "h22c", "MON_ALL.h22.dev.parquet")):
        (ref_root / d).mkdir(parents=True, exist_ok=True)
        e.D[["date", "ticker", "rv"]].assign(f=S[name]).to_parquet(ref_root / d / fn, index=False)


@functools.lru_cache(maxsize=1)
def shared() -> tuple:
    """(root, ref_root) общего мира на весь прогон (строится один раз; удаляется при выходе)."""
    d = Path(tempfile.mkdtemp(prefix="h22g_world_"))
    atexit.register(shutil.rmtree, d, ignore_errors=True)
    write_world(d / "root")
    write_refs(d / "root", d / "ref")
    return d / "root", d / "ref"


def cand_for(ref_root: Path, name: str) -> W.Cand:
    """Кандидат с М17 dev синтетики (на реальных данных — из отчёта H22C): считается по проверенному ряду."""
    from models_v2.gl3v.lgbm_h22g import run
    cand = W.CANDS[name]
    ref = pd.read_parquet(ref_root / dict((lb, d) for lb, d, _ in cand.refs)[cand.final] / dict((lb, f) for lb, _, f in cand.refs)[cand.final])
    return dataclasses.replace(cand, m17_dev=run.m17_of(ref, ref["f"].to_numpy(), run.YEARS_DEV))


def paths_in(tmp: Path, ref_root: Path, name: str) -> W.Paths:
    return W.Paths(cand_for(ref_root, name), vorota_csv=tmp / "VOROTA.csv", doc_root=tmp / "doc", data_dir=tmp / "data", ref_root=ref_root)


def allow(paths: W.Paths, sha: str, status: str = "разрешено") -> None:
    paths.vorota_csv.write_text(f"candidate,status,code_sha256,date,note\n{paths.cand.name},{status},{sha},2026-12-04,тест\n", encoding="utf-8")


tree = TF.tree
