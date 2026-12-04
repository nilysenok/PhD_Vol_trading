"""Лист В4-H22F: синтетический мир 2014–2026 (панель RV, ряд F3 dev и full, ряды NOES/M22/S10av для проверенного dev-кода) в tmp_path.

ln RV(i,t) = mu_i + a_t + 0,35·e; прогноз знает рынок и слабо mu_i. Ряд full содержит строки с датой ≥ 2026-03-02 (часовые: их читать нельзя),
dev-ряд — строки с t⁺ ≤ 2021-12-31 (как боевой `T3c3.F3.h22.s0`). Прогнозы одинаковы в dev и full (PIT).
Опции: halt — остановка торгов бумаги (строки панели выпали), weekend — «сессии выходного дня» 2025 (дополнительные даты).
"""
from __future__ import annotations

import atexit
import functools
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import load, report
from models_v2.gl3v.lgbm_h22f import window as W

H = 22
T = 3150  # 2014-06-02 … 2026-07: годы 2017–2025 и «запретный» хвост после 2026-03-02
NOISE = 0.15
DATES = pd.bdate_range("2014-06-02", periods=T)
FIRST = int(np.searchsorted(DATES, pd.Timestamp("2017-01-03")))
FORBID = int(np.searchsorted(DATES, W.FORBIDDEN_FROM))
N = len(load.TICKERS)


def make_panel(seed: int = 0, corrupt_from: int | None = None) -> tuple:
    rng = np.random.default_rng(seed)
    mu = rng.normal(0, 0.5, N)
    a = np.cumsum(rng.normal(0, 0.05, T)) * 0.5
    ln = mu[None, :] + a[:, None] + 0.35 * rng.normal(size=(T, N))
    rv = np.exp(ln - 8.0)
    if corrupt_from is not None:
        rv[corrupt_from:] *= 7.0
    return rv, a, mu


def forecasts(a: np.ndarray, mu: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(100 + seed)
    return a[:, None] + 0.3 * mu[None, :] - 8.0 - 0.25 + NOISE * rng.normal(size=(T, N))


def panel_frame(rv: np.ndarray, drop: dict | None = None) -> pd.DataFrame:
    """Панель date, ticker, rv; drop {тикер: (с, по)} — сессии, которых у бумаги нет (остановка торгов)."""
    P = pd.DataFrame({"date": np.repeat(DATES, N), "ticker": list(load.TICKERS) * T, "rv": rv.ravel()})
    for tk, (i0, i1) in (drop or {}).items():
        P = P[~((P["ticker"] == tk) & (P["date"] >= DATES[i0]) & (P["date"] <= DATES[i1]))]
    return P.reset_index(drop=True)


def series_frame(P: pd.DataFrame, lf: np.ndarray, idx: np.ndarray) -> pd.DataFrame:
    """Ряд (date, ticker, rv = цель на h СЕССИЙ СВОЕЙ бумаги вперёд, f) для сессий idx; бумаги без строки в панели пропускаются."""
    parts = []
    for j, tk in enumerate(load.TICKERS):
        s = P[P["ticker"] == tk].reset_index(drop=True)
        sd = s["date"].to_numpy("datetime64[ns]")
        want = DATES[idx].to_numpy("datetime64[ns]")
        k = np.searchsorted(sd, want)
        ok = (k + H < len(sd)) & (k < len(sd))
        ok[ok] &= sd[k[ok]] == want[ok]
        k, i = k[ok], idx[ok]
        parts.append(pd.DataFrame({"date": sd[k], "ticker": tk, "rv": s["rv"].to_numpy()[k + H], "f": np.exp(lf[i, j]), "tp": sd[k + H]}))
    return pd.concat(parts).sort_values(["date", "ticker"]).reset_index(drop=True)


def write_world(root: Path, seed: int = 0, corrupt_from: int | None = None, drop: dict | None = None, ref_dir: Path | None = None) -> Path:
    """Пишет панель, ряд F3 full (`W.SERIES_FULL`), ряды dev для проверенного кода и (если задан ref_dir) проверенные dev-ряды S1–S3 от `lgbm_h22a`."""
    clean, a, mu = make_panel(seed)
    rv = make_panel(seed, corrupt_from)[0]
    P = panel_frame(rv, drop)
    (root / "moex_volatility/data/features").mkdir(parents=True, exist_ok=True)
    (root / load.T3).mkdir(parents=True, exist_ok=True)
    P.to_parquet(root / load.PANEL, index=False)
    noes = {s: forecasts(a, mu, s) for s in load.SEEDS}
    out = {"T3c3.F3.h22.s0": np.mean(list(noes.values()), axis=0), "T3c7.S10av.h22.s0": np.mean(list(noes.values()) + [forecasts(a, mu, 9)], axis=0)}
    for s in load.SEEDS:
        out[f"T3c3.NOES.h22.s{s}"] = noes[s]
        out[f"T3c11.M22.h22.s{s}"] = noes[s] + 0.2
    idx = np.arange(FIRST, T)
    for name, lf in out.items():
        full = series_frame(P, lf, idx)
        dev = full[full["tp"] <= W.CUT_DEV].drop(columns="tp")
        dev.to_parquet(root / load.T3 / f"{name}.parquet", index=False)
        if name == "T3c3.F3.h22.s0":
            full.drop(columns="tp").to_parquet(root / W.SERIES_FULL, index=False)
    if ref_dir is not None:
        ref_dir.mkdir(parents=True, exist_ok=True)
        R = report.build(root)
        for n, df in report.series_frames(R).items():
            if n in ("F3.S1", "F3.S2", "F3.S3"):
                df.to_parquet(ref_dir / f"{n.replace('.', '_')}.h22.dev.parquet", index=False)
    return root


@functools.lru_cache(maxsize=1)
def shared() -> tuple:
    """(root, ref_dir) одного общего мира на весь прогон (строится один раз; удаляется при выходе)."""
    d = Path(tempfile.mkdtemp(prefix="h22f_world_"))
    atexit.register(shutil.rmtree, d, ignore_errors=True)
    return write_world(d / "root", ref_dir=d / "ref"), d / "ref"


def tree(p: Path) -> dict:
    """Снимок каталога: {путь: (размер, sha256)} — для проверок «ничего не записано»."""
    import hashlib
    return {str(f.relative_to(p)): (f.stat().st_size, hashlib.sha256(f.read_bytes()).hexdigest()) for f in sorted(p.rglob("*")) if f.is_file()} if p.exists() else {}


def paths_in(tmp: Path, ref_dir: Path) -> W.Paths:
    return W.Paths(vorota_csv=tmp / "VOROTA.csv", doc_dir=tmp / "doc", data_dir=tmp / "data", ref_dir=ref_dir)


def allow(paths: W.Paths, sha: str, status: str = "разрешено") -> None:
    paths.vorota_csv.write_text(f"candidate,status,code_sha256,date,note\n{W.CANDIDATE},{status},{sha},2026-12-04,тест\n", encoding="utf-8")
