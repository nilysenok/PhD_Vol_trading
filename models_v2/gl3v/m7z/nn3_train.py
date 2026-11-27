"""Бегун обучения Р3-NN (Ж-313 п. 5): register · train · assemble — упрощённые LSTM-32 и GRU-32 (`NN3_CARD.md`).

python3 -W ignore -m models_v2.gl3v.m7z.nn3_train register
python3 -W ignore -m models_v2.gl3v.m7z.nn3_train train --arch lstm,gru --tickers A,B --steps 2017-2026   # 1 процесс, 1 поток; через `zapusk`
python3 -W ignore -m models_v2.gl3v.m7z.nn3_train assemble --arch lstm|gru --scope dev|full
Счёт без регистрации на все h и при несовпадении calc_sha / params_sha с реестром запрещён. Файл кэша хранит calc_sha и params_sha: сборка
отвергает чужие (ключ кэша = код + спецификация + имя файла). Отчёт и проверка — `nn3_report`.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.gl3v.common import data as D  # noqa: E402
from models_v2.gl3v.common import evalq, reestr  # noqa: E402

from . import gjr_close_run as R  # noqa: E402
from . import nn3_fit as NF  # noqa: E402
from ..m7 import spec  # noqa: E402

HERE = Path(__file__).resolve()
OUT = spec.OUT
CACHE = OUT / "cache_nn3"
CARD = R.DOC / "NN3_CARD.md"
ARCHS = ("lstm", "gru")
IDS = {a: {s: f"M7r3.{a.upper()}S.{s}" for s in ("dev", "full")} for a in ARCHS}
NOTE = "Ж-313 Р3-NN: упрощение LSTM / GRU (32 скрытых нейрона вместо 64); исследовательский результат"
DEV_YEARS = tuple(range(2017, 2022))


def calc_sha() -> str:
    return R.sha_of_v1(R.closure([HERE]))


def params(arch: str, scope: str) -> dict:
    return {"arch": arch, "scope": scope, "hidden": NF.HIDDEN, "layers": NF.LAYERS, "dropout": 0.2, "features": spec.FC, "seq": spec.SEQ, "batch": 32, "lr": 1e-3,
            "epochs": spec.EPOCHS, "patience": spec.PATIENCE, "seeds": spec.SEEDS, "steps": spec.STEPS[scope], "train": "t+ <= 31.12.(Y-2)",
            "val": "year Y-1, t+ <= 31.12.(Y-1)", "avg": "exp(mean yhat)"}


def params_sha(arch: str, scope: str) -> str:
    card = hashlib.sha256(CARD.read_bytes()).hexdigest()
    return hashlib.sha256((card + json.dumps(params(arch, scope), sort_keys=True, default=str)).encode()).hexdigest()


def register() -> None:
    for a, d in IDS.items():
        for scope, sid in d.items():
            for h in spec.HORIZONS:
                reestr.register(sid, "M7", "r3", scope, calc_sha(), params_sha(a, scope), note=NOTE, h=h)


def guard(arch: str, scope: str) -> None:
    sid = IDS[arch][scope]
    rows = [r for r in reestr.read() if r["kind"] == "reg" and r["id"] == sid]
    if {r["h"] for r in rows} != {str(h) for h in spec.HORIZONS}:
        raise SystemExit(f"{sid}: не зарегистрирован на все h — счёт запрещён")
    if any(r["code_sha"] != calc_sha() or r["params_sha"] != params_sha(arch, scope) for r in rows):
        raise SystemExit(f"{sid}: code_sha или params_sha реестра != текущему")


def cache_path(arch: str, tk: str, h: int, Y: int) -> Path:
    return CACHE / f"{arch}_{tk}_h{h}_{Y}.parquet"


def run_train(archs, tickers, steps) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    panels = {}
    for Y in steps:
        sc = "dev" if Y <= 2021 else "full"
        for a in archs:
            guard(a, sc)
        panels.setdefault(sc, D.load(sc))
        for tk in tickers:
            g = panels[sc][panels[sc]["ticker"] == tk].sort_values("date").reset_index(drop=True)
            for h in spec.HORIZONS:
                for a in archs:
                    if cache_path(a, tk, h, Y).exists():
                        continue
                    r = NF.run_step(g, h, Y, a)
                    r["calc_sha"], r["params_sha"] = calc_sha(), params_sha(a, sc)
                    r.to_parquet(cache_path(a, tk, h, Y), index=False)
                    print(a, tk, h, Y, f"{r['sec'].iloc[0]:.0f}s", [int(r[f'epochs{s}'].iloc[0]) for s in spec.SEEDS], flush=True)


def seed_mean(c: pd.DataFrame) -> pd.Series:
    return np.exp(c[[f"yh{s}" for s in spec.SEEDS]].mean(axis=1))


def read_cache(arch: str, tk: str, h: int, Y: int, scope: str) -> pd.DataFrame:
    p = cache_path(arch, tk, h, Y)
    if not p.exists():
        raise SystemExit(f"нет кэша {p.name}")
    c = pd.read_parquet(p)
    if (c["calc_sha"] != calc_sha()).any() or (c["params_sha"] != params_sha(arch, "dev" if Y <= 2021 else "full")).any():
        raise SystemExit(f"{p.name}: calc_sha или params_sha файла != текущему (ключ кэша)")
    return c


def d1_dev(fr: pd.DataFrame) -> float:
    L = evalq.align({"x": fr[["date", "ticker"]].assign(rv=fr["y"], f=fr["f"])})
    return float(evalq.d1(L, ["x"], years=DEV_YEARS).iloc[0])


def assemble(arch: str, scope: str) -> None:
    guard(arch, scope)
    panel = D.load(scope)
    for h in spec.HORIZONS:
        c = pd.concat([read_cache(arch, tk, h, Y, scope) for Y in spec.STEPS[scope] for tk in D.TICKERS])
        c["f"] = seed_mean(c)
        pr = D.pairs(panel, h)
        pr = pr[pr["date"].dt.year.isin(spec.STEPS[scope])][["date", "ticker", "y", "tp"]].rename(columns={"tp": "t_plus"})
        out = pr.merge(c[["date", "ticker", "step", "f"]], on=["date", "ticker"], how="left", validate="one_to_one")
        if out["f"].isna().any() or not (out["f"] > 0).all():
            raise SystemExit(f"{arch} {scope} h={h}: нет прогноза у {int(out['f'].isna().sum())} строк пар или f <= 0")
        out = out.sort_values(["ticker", "date"]).reset_index(drop=True)
        out.to_parquet(OUT / f"M7-NN3-{arch.upper()}-{scope}_h{h}.parquet", index=False)
        reestr.record(IDS[arch][scope], d1_dev(out), h=h)
        print("NN3", arch, scope, h, len(out), "D1 dev", round(d1_dev(out), 5), flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "train", "assemble"])
    ap.add_argument("--arch", default="lstm,gru")
    ap.add_argument("--tickers", default=",".join(D.TICKERS))
    ap.add_argument("--steps", default="2017-2026")
    ap.add_argument("--scope", default="dev", choices=["dev", "full"])
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "register":
        register()
    elif a.cmd == "train":
        lo, hi = (int(x) for x in a.steps.split("-"))
        run_train(a.arch.split(","), a.tickers.split(","), range(lo, hi + 1))
    else:
        assemble(a.arch, a.scope)
    return 0


if __name__ == "__main__":
    sys.exit(main())
