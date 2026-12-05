"""Диагностика после просмотра (НЕ из карточек; раскрывается в отчёте): шум «выкинуть 23 строки». Строка «база с исключением IRAO» заметно хуже базы (F3x против F3); чтобы отличить эффект именно задетых
пар от разброса обучения, F3 обучается с исключением 23 СЛУЧАЙНЫХ пар (не IRAO-дефект, t⁺ ≤ 31.12.2015 — они в обучении каждого шага, как задетые), той же схемой и кодом (`shagi_t.global_step`, вид F3x).
Ряды — `data/regen/gl3v_lgbm/h22t/diag/F3r.*`; в таблицы листа не входят и на принятие ступеней не влияют. Число обучений — 15.
Запуск: `python3 -W ignore -m models_v2.gl3v.lgbm_h22t.diag_t --data-root R (--fit [--seed S] | --eval)`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22t import mir_t, ocenka_t, rjady, shagi_t
from models_v2.gl3v.lgbm_h22t import reglam as rg

DIAG = rjady.OUT / "diag"
RNG_SEED = 20261205


def random_mask(pr: pd.DataFrame, excl: np.ndarray) -> np.ndarray:
    """23 случайные строки из пула: не задетые пары, t⁺ ≤ 31.12.2015 (входят в обучение каждого шага); генератор по фиксированному зерну."""
    pool = np.where(~excl & (pr["tp"] <= pd.Timestamp(2015, 12, 31)).to_numpy())[0]
    m = np.zeros(len(pr), bool)
    m[np.random.default_rng(RNG_SEED).choice(pool, rg.N_PAIRS, replace=False)] = True
    return m


def fit(root, seeds=rg.SEEDS) -> None:
    pr, X, y, cols, excl = rjady.world(root)
    mask = random_mask(pr, excl)
    DIAG.mkdir(parents=True, exist_ok=True)
    (DIAG / "F3r.mask.json").write_text(json.dumps({"rng_seed": RNG_SEED, "rows": [[str(r.ticker), str(r.date.date())] for r in pr[mask].itertuples()]}, ensure_ascii=False, indent=1))
    for s in seeds:
        for Y in rg.YEARS:
            p = DIAG / f"F3r.h22.s{s}.y{Y}.parquet"
            if p.exists():
                continue
            r = shagi_t.global_step("F3x", pr, X, y, cols, Y, s, mask)
            r["test"].to_parquet(p.with_suffix(".tmp"))
            p.with_suffix(".tmp").replace(p)
            print(f"F3r seed={s} year={Y} готов", flush=True)


def evaluate(root) -> dict:
    """Эффект замены F3 на F3r / F3x в ENS (с MON как есть) под слоями к ENS.K и М17 собственных рядов: чем отличается IRAO-исключение от случайного."""
    e, _, S = mir_t.build_env(root)
    D = e.D
    out = {}
    fr = {s: pd.concat([pd.read_parquet(DIAG / f"F3r.h22.s{s}.y{Y}.parquet") for Y in rg.YEARS], ignore_index=True) for s in rg.SEEDS}
    fx = rjady.load_kind("F3x", root)[0]
    mons = {s: D[f"m{s}"].to_numpy() for s in rg.SEEDS}
    for nm, frames in (("F3r", fr), ("F3x", fx)):
        xs, x = ocenka_t.geo_frames(D, frames)
        ocenka_t.add(e, S, nm, ocenka_t.ens.ens3(x, D["mon"].to_numpy(), x, 0.0), {s: ocenka_t.ens.ens3(xs[s], mons[s], xs[s], 0.0) for s in rg.SEEDS})
        m = ocenka_t.W.met(D, S, ocenka_t.BASE, f"{nm}.ALL")
        out[nm] = {"M17_ряд_F3": ocenka_t.ens.own_m17(D, x), "M17_ENS_с_этим_F3": m["m17_cand"], "эффект_к_ENS.K_%": m["gain_pct"], "годы_%": [round(g, 2) for g in m["year_gain_pct"]]}
    out["F3"] = {"M17_ряд_F3": ocenka_t.ens.own_m17(D, D["f3"].to_numpy()), "M17_ENS_с_этим_F3": ocenka_t.ens.own_m17(D, S["ENS.ALL"])}
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    root = a[a.index("--data-root") + 1]
    if "--fit" in a:
        fit(root, (int(a[a.index("--seed") + 1]),) if "--seed" in a else rg.SEEDS)
    elif "--eval" in a:
        for k, v in evaluate(root).items():
            print(k, v)
    else:
        print("использование: --data-root R (--fit [--seed S] | --eval)")
        sys.exit(2)
