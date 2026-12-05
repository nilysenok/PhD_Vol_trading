"""Общее для скриптов проверки F14 (взято из проверки H1F; без импорта lgbm_h1g / lgbm_h1f / lgbm_h1a / lgbm_h1b): чтение с предикатом date < limit, признаки объёма,
спецификация full, драйвер шага (цепочка и TR), ансамбль, оценка. Закрытые функции: t3.c2core.matrix2/fit_one, t3.eng.make_split,
t3.post.apply_k, t3c10.fit.fit_step, common.data."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models_v2.gl3v.common import data
from models_v2.gl3v.t3 import c2core, eng, post
from models_v2.gl3v.t3c10 import fit as t3fit

EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/6448fdf1-f6ed-4b0f-a82f-5f6adf9c5a67/scratchpad/prov_f14")
SCR.mkdir(parents=True, exist_ok=True)
FWD = pd.Timestamp("2026-03-02")
SEEDS = (42, 43, 44)
YEARS = tuple(range(2017, 2026))
THREADS = 3
F_DISS = EXT / "moex_volatility/data/features/features_all.parquet"
F_PIT = EXT / "data/regen/features_pit_v3.parquet"
RG4F = EXT / "data/regen/gl3v/T3/T3c5.RG4f.full.h1.s42.json"
F2F = EXT / "data/regen/gl3v/T3/T3c5.F2f.full.h1.s0.parquet"
AUTH = Path("data/regen/gl3v_lgbm/h1f")


def _bound(path, limit):
    t = pq.read_schema(str(path)).field("date").type
    return limit.date() if pa.types.is_date(t) else limit


class _Shim:
    """Подмена pandas внутри common.data: read_parquet входов — с предикатом date < limit ПРИ чтении."""

    def __init__(self, limit):
        self.limit, self.calls = limit, []

    def __getattr__(self, n):
        return getattr(pd, n)

    def read_parquet(self, path, *a, **kw):
        if str(path) in (str(F_DISS), str(F_PIT)):
            self.calls.append((Path(path).name, str(self.limit.date())))
            return pd.read_parquet(path, *a, filters=[("date", "<", _bound(path, self.limit))], **kw)
        return pd.read_parquet(path, *a, **kw)


def clear():
    c2core._C.clear()
    eng._CACHE.clear()


class source:
    """with source(limit): входы читаются только с date < limit (по умолчанию 2026-03-02)."""

    def __init__(self, limit=FWD):
        assert limit <= FWD
        self.limit = limit

    def __enter__(self):
        self.old = (data.pd, data.FEATURES_DISS, data.FEATURES_PIT_V3)
        data.FEATURES_DISS, data.FEATURES_PIT_V3 = F_DISS, F_PIT
        self.sh = _Shim(self.limit)
        data.pd = self.sh
        clear()
        return self.sh

    def __exit__(self, *e):
        data.pd, data.FEATURES_DISS, data.FEATURES_PIT_V3 = self.old
        clear()


def read_panel(limit=FWD) -> pd.DataFrame:
    """date, ticker, volume 17 бумаг, date ≤ 2026-02-27 (как CUT full), с предикатом при чтении; сортировка (ticker, date)."""
    assert limit <= FWD, f"граница чтения {limit.date()} позже 2026-03-02"  # отказ ДО чтения
    t = _bound(F_DISS, limit)
    p = pd.read_parquet(F_DISS, columns=["date", "ticker", "volume"], filters=[("date", "<", t)])
    p["date"] = pd.to_datetime(p["date"])
    assert p["date"].max() < FWD
    p = p[(p["date"] <= data.CUT["full"]) & p["ticker"].isin(data.TICKERS)]
    return p.sort_values(["ticker", "date"]).reset_index(drop=True)


def vol_feats(panel: pd.DataFrame, mode: str = "honest") -> pd.DataFrame:
    """vol20, vol60 циклом по карточке H1-1. mode: honest — окно из w строк бумаги ДО d; incl_d — окно включает d (мутант);
    plus1 — признак дня d+1 в строке d (мутант)."""
    out = []
    for t, g in panel.sort_values(["ticker", "date"]).groupby("ticker"):
        v = g["volume"].to_numpy(float)
        res = {"vol20": np.full(len(v), np.nan), "vol60": np.full(len(v), np.nan)}
        for d in range(len(v)):
            if not v[d] > 0:
                continue
            for name, w in (("vol20", 20), ("vol60", 60)):
                prev = v[max(0, d - w + 1):d + 1] if mode == "incl_d" else v[max(0, d - w):d]
                prev = prev[prev > 0]
                if len(prev) >= 10:
                    res[name][d] = np.log(v[d]) - np.log(np.median(prev))
        f = pd.DataFrame({"date": g["date"].to_numpy(), "ticker": t, **res})
        if mode == "plus1":
            f[["vol20", "vol60"]] = f[["vol20", "vol60"]].shift(-1)
        out.append(f)
    return pd.concat(out, ignore_index=True)


def spec_full() -> dict:
    """Спецификация F2f full: из записанного T3c5.RG4f.full (выпуск), проверена против chain_h1.json и своей медианы (p5_bounds)."""
    return json.loads(RG4F.read_text())["spec"]


def inputs(limit=FWD):
    """(pr, X, y, off, valid, cols) full, чтение с предикатом; X — 234 признака."""
    with source(limit) as sh:
        r = c2core.matrix2(1, "mix_nan", "ln", "full")
    pr = r[0]
    assert max(pr["date"].max(), pr["tp"].max()) < FWD
    return r, sh.calls


def attach(pr: pd.DataFrame, F: pd.DataFrame, names=("vol20", "vol60")) -> np.ndarray:
    Z = pr[["ticker", "date"]].merge(F[["date", "ticker", *names]], on=["date", "ticker"], how="left", validate="many_to_one")
    return Z[list(names)].to_numpy(float)


def step_paths(tag: str, seed: int, Y: int):
    return SCR / f"{tag}.s{seed}.Y{Y}.pkl"


def run_step(inp, X2, sp, seed: int, Y: int, threads: int = THREADS) -> dict:
    """Один шаг Y зерна seed: цепочка (fit_one) и TR (fit_step refit=True). Возвращает кадры теста / ES и мета."""
    pr, _, y, off, valid, _ = inp
    sp = {**sp, "hp": {"n_jobs": threads}}
    ch = c2core.fit_one(pr, X2, y, off, valid, Y, sp, 1, seed)
    tr = t3fit.fit_step(pr, X2, y, Y, sp, seed, True)
    tr["test"] = tr["test"].merge(pr[["date", "ticker", "tp"]], on=["date", "ticker"], how="left", validate="one_to_one")
    return {"chain": ch, "tr": tr}


def assemble(parts: dict) -> dict:
    """parts: {Y: run_step(...)} для одного зерна → {'chain': K1p-ряд, 'tr': K1p-ряд, 'ens': ряд ансамбля ½+½}. K1p — post.apply_k по ES шагов."""
    ys = sorted(parts)
    c_t = pd.concat([parts[Y]["chain"]["test"] for Y in ys], ignore_index=True)
    c_e = pd.concat([parts[Y]["chain"]["es"] for Y in ys], ignore_index=True)
    t_t = pd.concat([parts[Y]["tr"]["test"] for Y in ys], ignore_index=True)
    t_e = pd.concat([parts[Y]["tr"]["es"] for Y in ys], ignore_index=True)
    chain, tr = post.apply_k("K1p", c_t, c_e), post.apply_k("K1p", t_t, t_e)
    a = chain.sort_values(["ticker", "date"]).reset_index(drop=True)
    b = tr.sort_values(["ticker", "date"]).reset_index(drop=True)
    assert a["date"].equals(b["date"]) and a["ticker"].equals(b["ticker"])
    ens = a[["date", "ticker", "rv"]].assign(f=np.exp(0.5 * np.log(a["f"]) + 0.5 * np.log(b["f"])))
    return {"chain": chain, "tr": tr, "ens": ens}


def geo(frames: list) -> pd.DataFrame:
    fr = [f.sort_values(["ticker", "date"]).reset_index(drop=True) for f in frames]
    for f in fr[1:]:
        assert f["date"].equals(fr[0]["date"]) and f["ticker"].equals(fr[0]["ticker"])
    return fr[0][["date", "ticker", "rv"]].assign(f=np.exp(np.mean([np.log(f["f"].to_numpy()) for f in fr], axis=0)))


def qlike(rv, f):
    r = np.asarray(rv, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def losses(df: pd.DataFrame, years=YEARS) -> pd.DataFrame:
    """Строки rv > 0, годы из years; столбец q."""
    d = df[(df["rv"] > 0)].copy()
    d["date"] = pd.to_datetime(d["date"])
    d["year"] = d["date"].dt.year
    d = d[d["year"].isin(list(years))].sort_values(["date", "ticker"]).reset_index(drop=True)
    d["q"] = qlike(d["rv"], d["f"])
    return d


def m17(d: pd.DataFrame, years=None) -> float:
    """М17: среднее по 17 бумагам QLIKE бумаги (строки лет years)."""
    x = d if years is None else d[d["year"].isin(list(years))]
    t = x.groupby("ticker")["q"].mean()
    assert len(t) == 17
    return float(t.mean())


def f2f_base(years=YEARS) -> pd.DataFrame:
    b = pd.read_parquet(F2F, filters=[("date", "<", _bound(F2F, FWD))])
    b["date"] = pd.to_datetime(b["date"])
    assert b["date"].max() < FWD
    return b[b["date"].dt.year.isin(list(years))].reset_index(drop=True)
