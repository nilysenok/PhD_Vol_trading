"""Бегун M7-R: register (18 строк реестра ДО счёта) · gjr · nn (кэш частей) · assemble (ряды + результат в реестр).

python3 -m models_v2.gl3v.m7.run register
python3 -m models_v2.gl3v.m7.run gjr --scope dev|full
python3 -m models_v2.gl3v.m7.run nn --steps 2017-2021 [--arch lstm,gru] [--tickers A,B]   # 1 поток, 1 процесс
python3 -m models_v2.gl3v.m7.run assemble --model LSTM|GRU --scope dev|full
"""
from __future__ import annotations

import argparse
import os
import sys

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.gl3v.common import data as D  # noqa: E402
from models_v2.gl3v.common import evalq, reestr  # noqa: E402

from . import spec  # noqa: E402

CACHE = spec.OUT / "cache"
YEARS_DEV = tuple(range(2017, 2022))


def register() -> None:
    for scope in ("dev", "full"):
        for m in spec.MODELS:
            for h in spec.HORIZONS:
                reestr.register(spec.series_id(m, scope), "M7", "1", scope, spec.code_sha(), spec.params_sha(m, scope),
                                note=spec.NOTE, h=h)


def guard(model: str, scope: str) -> None:
    """Счёт запрещён без строк реестра с тем же code_sha (регистрация до счёта)."""
    rows = [r for r in reestr.read() if r["kind"] == "reg" and r["id"] == spec.series_id(model, scope)]
    if {r["h"] for r in rows} != {str(h) for h in spec.HORIZONS}:
        raise SystemExit(f"{spec.series_id(model, scope)}: не зарегистрирован на все h — счёт запрещён")
    if any(r["code_sha"] != spec.code_sha() for r in rows):
        raise SystemExit(f"{spec.series_id(model, scope)}: code_sha реестра != текущему коду")


def dev_d1(fr: pd.DataFrame) -> float:
    L = evalq.align({"x": fr[["date", "ticker"]].assign(rv=fr["y"], f=fr["f"])})
    return float(evalq.d1(L, ["x"], years=YEARS_DEV).iloc[0])


def finish(model: str, scope: str, h: int, fr: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Ряд строго на ключах пар панели (года шагов), parquet, результат dev в реестр."""
    steps = spec.STEPS[scope]
    pr = D.pairs(panel, h)
    pr = pr[pr["date"].dt.year.isin(steps)][["date", "ticker", "y", "tp"]].rename(columns={"tp": "t_plus"})
    out = pr.merge(fr, on=["date", "ticker"], how="left", validate="one_to_one")
    if out["f"].isna().any() or not (out["f"] > 0).all():
        raise SystemExit(f"{model} {scope} h={h}: нет прогноза у {int(out['f'].isna().sum())} строк пар или f <= 0")
    out = out.sort_values(["ticker", "date"]).reset_index(drop=True)
    out.to_parquet(spec.OUT / f"M7-{model}-{scope}_h{h}.parquet", index=False)
    try:
        reestr.record(spec.series_id(model, scope), dev_d1(out), h=h)
    except reestr.RegistryError as e:
        print("реестр:", e)
    return out


def run_gjr(scope: str) -> None:
    from . import gjr
    guard("GJR", scope)
    panel = D.load(scope)
    parts, flags = [], []
    for tk in D.TICKERS:
        r, f = gjr.run_ticker(tk, scope)
        parts.append(r)
        flags.append(f)
        print("GJR", scope, tk, flush=True)
    allr, fl = pd.concat(parts), pd.concat(flags)
    fl.to_csv(spec.OUT / f"M7-GJR-{scope}_steps.csv", index=False)
    for h in spec.HORIZONS:
        finish("GJR", scope, h, allr[["date", "ticker", "step", f"f{h}"]].rename(columns={f"f{h}": "f"}), panel)
    # контроль к1 «как печатано» (σ² дня t, одинаково по h): таблица, не регистрируется
    now = allr[["date", "ticker", "f_now"]].rename(columns={"f_now": "f"})
    now.to_parquet(spec.OUT / f"M7-GJRNOW-{scope}.parquet", index=False)


def cache_path(arch: str, tk: str, h: int, Y: int):
    return CACHE / f"{arch}_{tk}_h{h}_{Y}.parquet"


def run_nn(steps: range, archs, tickers) -> None:
    from . import nn
    CACHE.mkdir(parents=True, exist_ok=True)
    panels = {}
    for Y in steps:
        sc = "dev" if Y <= 2021 else "full"
        for a in archs:
            guard(a.upper(), sc)
        panels.setdefault(sc, D.load(sc))
        for tk in tickers:
            g = panels[sc][panels[sc]["ticker"] == tk].sort_values("date").reset_index(drop=True)
            for h in spec.HORIZONS:
                for a in archs:
                    p = cache_path(a, tk, h, Y)
                    if p.exists():
                        continue
                    r = nn.run_step(g, h, Y, a)
                    r.to_parquet(p, index=False)
                    print(a, tk, h, Y, f"{r['sec'].iloc[0]:.0f}s", [int(r[f'epochs{s}'].iloc[0]) for s in spec.SEEDS], flush=True)


def seed_mean(c: pd.DataFrame) -> pd.Series:
    """Итоговый ряд = exp(среднее ŷ по зёрнам) (среднее в логе, карточка разд. 2)."""
    return np.exp(c[[f"yh{s}" for s in spec.SEEDS]].mean(axis=1))


def assemble(model: str, scope: str) -> None:
    arch, panel = model.lower(), D.load(scope)
    for h in spec.HORIZONS:
        parts = []
        for Y in spec.STEPS[scope]:
            for tk in D.TICKERS:
                p = cache_path(arch, tk, h, Y)
                if not p.exists():
                    raise SystemExit(f"нет кэша {p.name}")
                parts.append(pd.read_parquet(p))
        c = pd.concat(parts)
        c["f"] = seed_mean(c)
        fr = finish(model, scope, h, c, panel)
        print(model, scope, h, len(fr), "D1 dev", round(dev_d1(fr), 5), flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "gjr", "nn", "assemble"])
    ap.add_argument("--scope", default="dev")
    ap.add_argument("--model", default="LSTM")
    ap.add_argument("--steps", default="2017-2021")
    ap.add_argument("--arch", default="lstm,gru")
    ap.add_argument("--tickers", default=",".join(D.TICKERS))
    a = ap.parse_args(argv)
    spec.OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "register":
        register()
    elif a.cmd == "gjr":
        run_gjr(a.scope)
    elif a.cmd == "nn":
        lo, hi = (int(x) for x in a.steps.split("-"))
        run_nn(range(lo, hi + 1), a.arch.split(","), a.tickers.split(","))
    else:
        assemble(a.model, a.scope)


if __name__ == "__main__":
    sys.exit(main())
