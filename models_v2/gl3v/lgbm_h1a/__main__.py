"""Лист В2-H1A: CLI. Неизвестная команда или флаг — отказ (rc 2) до любой записи; `--check*` ничего не обучают и не пишут.

  features [--crosscheck] | train <BASE|VOL|RNG|BOTH> <42|43|44> | control <VOL|BOTH> <0..19> | batch <base|2x2|ctrl-vol|ctrl-both>
  table [--base-only] | ens | journal | --check | --check-bounds        общие флаги: --data-root P, --threads N (≤ 3)
"""
from __future__ import annotations

import sys
from pathlib import Path

from models_v2.gl3v.lgbm_h1a import feats, guard, shift, walk

USAGE = __doc__
CFG = {"BASE": [], "VOL": feats.GROUPS["VOL"], "RNG": feats.GROUPS["RNG"], "BOTH": feats.GROUPS["BOTH"]}
CTRL_SEED = 42


def ctrl_cfg(group: str, k: int) -> str:
    return f"C{group}{k:02d}"


def split_flags(a: list):
    """-> (аргументы без общих флагов, data-root, потоки) или None при неизвестном/неполном флаге."""
    ext, thr, rest, i = guard.EXT, 3, [], 0
    while i < len(a):
        if a[i] in ("--data-root", "--threads") and i + 1 < len(a):
            if a[i] == "--data-root":
                ext = Path(a[i + 1])
            elif a[i + 1].isdigit() and 1 <= int(a[i + 1]) <= 3:
                thr = int(a[i + 1])
            else:
                return None
            i += 2
        elif a[i].startswith("--") and a[i] not in ("--check", "--check-bounds", "--crosscheck", "--base-only"):
            return None
        else:
            rest.append(a[i])
            i += 1
    return rest, ext, thr


def train_one(cfg: str, seed: int, names, lag, ext, thr) -> None:
    print(f"{cfg} s{seed}: {walk.run_series(cfg, seed, names, lag=lag, threads=thr, ext=ext)}", flush=True)


def batch(name: str, ext, thr) -> None:
    lags = shift.lags()
    if name == "base":
        jobs = [("BASE", s, [], None) for s in walk.SEEDS]
    elif name == "2x2":
        jobs = [(c, s, CFG[c], None) for c in ("VOL", "BOTH", "RNG") for s in walk.SEEDS]
    else:
        g = "VOL" if name == "ctrl-vol" else "BOTH"
        jobs = [(ctrl_cfg(g, k), CTRL_SEED, CFG[g], lags[k]) for k in range(shift.N_REAL)]
    for cfg, s, names, lag in jobs:
        train_one(cfg, s, names, lag, ext, thr)


def main(a: list) -> int:
    sf = split_flags(a)
    if sf is None:
        print(USAGE)
        return 2
    r, ext, thr = sf
    if r and r[0] == "train" and len(r) == 3 and r[1] in CFG and r[2].isdigit() and int(r[2]) in walk.SEEDS:
        train_one(r[1], int(r[2]), CFG[r[1]], None, ext, thr)
    elif r and r[0] == "control" and len(r) == 3 and r[1] in ("VOL", "BOTH") and r[2].isdigit() and int(r[2]) < shift.N_REAL:
        k = int(r[2])
        train_one(ctrl_cfg(r[1], k), CTRL_SEED, CFG[r[1]], shift.lags()[k], ext, thr)
    elif r and r[0] == "batch" and len(r) == 2 and r[1] in ("base", "2x2", "ctrl-vol", "ctrl-both"):
        batch(r[1], ext, thr)
    else:
        from models_v2.gl3v.lgbm_h1a import cli_more  # проверки и отчёты (отдельный файл: лимит 200 строк)
        return cli_more.dispatch(a, r, ext)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
