"""T3, цикл 2: ветка B — dart без ранней остановки, число деревьев n шага Y выбирается по QLIKE на ПРОШЛЫХ шагах.

Fit шага Y — все закрытые пары (t⁺ ≤ 31.12.(Y−1), `ref` P-деления). Для каждого n сетки (¼, ½, 1, 2)·n_json — отдельное обучение
(у dart усечение прогноза ≠ обучение на n деревьев). Выбор n(Y): среднее по шагам Y′ = 2017…Y−1 QLIKE тестовых пар шага Y′ с t⁺ ≤ 31.12.(Y−1)
(равные веса шагов); Y = 2017: n = n_json; tie → меньшее n. K на этой ветке не применяется.

Запуск: OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.t3.c2dart bench <h> | grid <h> <cfg> <seed> | finish <h> <cfg> <seed>
(spec ветки — из `c2stage.dart_spec`, JSON: C2/spec_<cfg>_h<h>.json).
"""
from __future__ import annotations
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.common import wf
from models_v2.gl3v.t3 import c2core, core, eng, keys

FACTORS = (0.25, 0.5, 1.0)  # ↺ A1 (C2_CARD_ADD1): без 2·n_json
DOC = core.ROOT / "docs/otchety/gl3v/T3/C2"


def grid_n(h: int) -> list:
    n = int(core.load_params(h)["n_estimators"])
    return [max(1, int(round(n * f))) for f in FACTORS]


def _q(rv, f) -> np.ndarray:
    r = np.asarray(rv, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def select_n(grid: pd.DataFrame, Y: int, ns: list) -> int:
    """n шага Y по прошлым шагам Y′ < Y, пары с t⁺ ≤ 31.12.(Y−1); без истории (Y = 2017) — n_json (третий элемент сетки)."""
    past = grid[(grid["step"] < Y) & (grid["tp"] <= pd.Timestamp(Y - 1, 12, 31))]
    if Y <= 2017 or past.empty:
        return ns[2]
    q = past.assign(q=_q(past["rv"], past["f"])).groupby(["step", "n"])["q"].mean().groupby("n").mean()
    return int(min(ns, key=lambda n: (round(float(q[n]), 12), n)))


def assemble(grid: pd.DataFrame, years, ns: list):
    parts, ch = [], {}
    for Y in years:
        ch[int(Y)] = select_n(grid, Y, ns)
        parts.append(grid[(grid["step"] == Y) & (grid["n"] == ch[int(Y)])][["date", "ticker", "rv", "f"]])
    return pd.concat(parts, ignore_index=True), ch


def _path(cfg, h, seed):
    return eng.OUT / f"{cfg}.h{h}.grid.s{seed}.parquet"


def train_grid(cfg: str, spec: dict, h: int, seed: int, years=wf.STEPS["dev"], ns=None) -> pd.DataFrame:
    """Обучения сетки по шагам; после каждого шага — дозапись (возобновление). ns — своя сетка (DB: только n_json)."""
    pr, X, y, off, valid, _ = c2core.matrix2(h, spec["feat"], spec.get("tgt", "ln"))
    p = _path(cfg, h, seed)
    grid = pd.read_parquet(p) if p.exists() else pd.DataFrame()
    done = set(grid["step"].unique()) if len(grid) else set()
    ns = ns or grid_n(h)
    for Y in years:
        if Y in done:
            continue
        _, _, test, ref = eng.make_split(pr, Y, {**spec, "split": "P", "esy": 1})
        ref = ref[valid[ref]]
        assert pr.loc[ref, "tp"].max() <= pd.Timestamp(Y - 1, 12, 31) and valid[test].all()
        rows = []
        for n in ns:
            c0 = time.process_time()
            m = lgb.LGBMRegressor(**eng._params(spec, h, seed, Y, n)).fit(X[ref], y[ref])
            nt = m.booster_.num_trees()
            assert nt <= n  # LightGBM останавливается сам, если нет разбиений (h = 5, n = 634: 626 деревьев) — число деревьев пишется
            rows.append(pr.loc[test, ["date", "ticker", "tp"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=c2core.pred(m, X, off, test),
                                                                     step=Y, n=n, n_trees=nt, cpu_s=time.process_time() - c0))
        grid = pd.concat([grid] + rows, ignore_index=True)
        grid.to_parquet(p)
    return grid


def finish(cfg: str, spec: dict, h: int, seed: int) -> dict:
    """Ряд ветки из сетки: `<cfg>.h<h>.s<seed>.parquet` + JSON (выбранные n по шагам)."""
    pq, js = eng.OUT / f"{cfg}.h{h}.s{seed}.parquet", eng.OUT / f"{cfg}.h{h}.s{seed}.json"
    keys.refuse_overwrite(pq, js)
    grid = train_grid(cfg, spec, h, seed)
    fc, ch = assemble(grid, wf.STEPS["dev"], grid_n(h))
    meta = {"cfg": cfg, "h": h, "seed": seed, "spec": spec, "k": None, "lightgbm": lgb.__version__, "grid_n": grid_n(h),
            "n_selected": ch, "code_sha": c2core.code_of(__file__), "scope": "dev", "data_sha": keys.data_sha(),
            "spec_sha": eng.spec_sha({**spec, "_k": None}, h, (seed,)), "cpu_s_total": float(grid.groupby(["step", "n"])["cpu_s"].first().sum())}
    fc.to_parquet(pq)
    js.write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=float))
    return {"fc": fc, "meta": meta}


def bench(h: int) -> None:
    """G6: один dart с n_json (и n = 2·n_json — оценка) на шаге 2021; печать процессо-секунд и оценки бюджета B1."""
    pr, X, y, off, valid, _ = c2core.matrix2(h, "mix_med", "ln")
    spec = eng.mk(feat="mix_med", boost="dart", split="P")
    _, _, test, ref = eng.make_split(pr, 2021, spec)
    ns, t = grid_n(h), {}
    for n in (ns[0], ns[2]):
        c0 = time.process_time()
        lgb.LGBMRegressor(**eng._params(spec, h, 42, 2021, n)).fit(X[ref], y[ref])
        t[n] = time.process_time() - c0
    est = sum(t[ns[0]] * (n / ns[0]) ** 1.5 for n in ns) * 5 * 3 / 3600  # грубо: степень 1,5 по n; 5 шагов, 3 seed
    print(json.dumps({"h": h, "n_fit": len(ref), "cpu_s": t, "est_B1_process_h": round(est, 2)}))


if __name__ == "__main__":
    cmd, hh = sys.argv[1], int(sys.argv[2])
    if cmd == "bench":
        bench(hh)
    else:
        cfg, sd = sys.argv[3], int(sys.argv[4])
        sp = json.loads((DOC / f"spec_{cfg}_h{hh}.json").read_text())
        print(json.dumps((train_grid if cmd == "grid" else finish)(cfg, sp, hh, sd).__class__.__name__))
