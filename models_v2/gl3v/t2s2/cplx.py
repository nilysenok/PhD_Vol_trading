"""Р5-SIMPXGB: сложность (43) и время (88) версий. Параметры = число листьев всех деревьев модели (из обученных моделей); база пересчитывается
собственным путём и сверяется с записанным рядом побитно (`measure_base`). Время — медиана трёх повторов, `n_jobs = 1`, год 2025, зерно 42:
обучение одной модели (по всем бумагам, модель одна на год и зерно) и прогноз на строках одной бумаги (SBER) за год. Измерение пишется в файл, отчёт его читает."""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

from models_v2.gl3v.t2 import steps
from models_v2.gl3v.t2s2 import calc, chain, spec as S


def meta_path(k: str, h: int):
    return S.OUT / f"{k}_h{h}.json"


def measure_base(h: int) -> None:
    """Модели базы (годы × зёрна) собственным путём; ряд сверяется с `T2U.Kv.r2` / `T2U.Kv` побитно по F и trees; сведения о моделях — в `B_h{h}.json`."""
    if meta_path("B", h).exists():
        return
    cx, info = calc.make_ctx(h), []
    for seed, p in zip(S.SEEDS, S.paths("B", h)):
        df, inf = calc.series(cx, S.BASE[h], seed)
        ref = pd.read_parquet(p)
        ref = ref[ref["step"].isin(S.YEARS)].sort_values(["date", "ticker"], ignore_index=True)
        got = df.sort_values(["date", "ticker"], ignore_index=True)
        if not (np.array_equal(got["F"].to_numpy(), ref["F"].to_numpy()) and np.array_equal(got["trees"].to_numpy(), ref["trees"].to_numpy())):
            raise SystemExit(f"база h{h} зерно {seed}: собственный путь не совпал с записанным рядом побитно")
        info += inf
    S.OUT.mkdir(parents=True, exist_ok=True)
    meta_path("B", h).write_text(json.dumps({"id": S.BASE_LABEL[h], "h": h, "cfg": S.BASE[h].__dict__, "models": info, "features": S.COLS["F8"]}, indent=1, sort_keys=True))


def complexity(k: str, h: int) -> dict:
    m = json.loads(meta_path(k, h).read_text())
    cfg = S.Cfg(**m["cfg"])
    md = m["models"]
    tr, lv = [x["trees"] for x in md], [x["leaves"] for x in md]
    diff = [f for f in cfg.__dict__ if getattr(cfg, f) != getattr(S.BASE[h], f)]
    return {"id": k, "features": len(S.COLS[cfg.cols]), "depth": cfg.depth, "trees_mean": float(np.mean(tr)), "trees_min": int(min(tr)), "trees_max": int(max(tr)),
            "leaves_model": float(np.mean(lv)), "leaves_min": int(min(lv)), "leaves_max": int(max(lv)), "n_models": len(md) // len(S.SEEDS),
            "n_diff": len(diff), "diff": diff, "components": 1, "seeds": len(S.SEEDS)}


def _median(f, n: int = 3) -> float:
    v = []
    for _ in range(n):
        t0 = time.perf_counter()
        f()
        v.append(time.perf_counter() - t0)
    return float(np.median(v))


def time_version(cx, cfg: S.Cfg, year: int = 2025, seed: int = 42) -> dict:
    """Секунды: обучение одной модели года `year` и прогноз на строках SBER этого года (`n_jobs = 1`)."""
    t, valid = cx.target("abs")
    X = calc.inputs(cx, cfg)
    A = calc.anchor(year, cfg.refit)
    fit = _median(lambda: calc.fit_anchor(cx, X, t, valid, cfg, A, seed))
    m, n, _ = calc.fit_anchor(cx, X, t, valid, cfg, A, seed)
    te = cx.test(year, np.ones(cx.n, dtype=bool))
    te = te[cx.ticker[te] == "SBER"]
    return {"fit_sec": round(fit, 3), "predict_sec": round(_median(lambda: steps.predict(m, X, te, n)), 4), "n_rows_sber": int(len(te)), "year": year, "seed": seed, "n_jobs": steps.BASE["n_jobs"]}


def time_path(h: int):
    return S.OUT / f"time_h{h}.json"


def measure_times(h: int, ids: list) -> None:
    """Время версий `ids` (+ база); уже измеренные не трогаются; запись атомарна."""
    cx = calc.make_ctx(h)
    cur = json.loads(time_path(h).read_text()) if time_path(h).exists() else {}
    for k in ["B"] + [i for i in ids if i != "B"]:
        if k not in cur:
            cur[k] = time_version(cx, S.BASE[h] if k == "B" else chain.cfg_by_id(k, h))
    tmp = time_path(h).with_suffix(".tmp")
    tmp.write_text(json.dumps(cur, indent=1, sort_keys=True))
    os.replace(tmp, time_path(h))


def times(h: int) -> dict:
    return json.loads(time_path(h).read_text()) if time_path(h).exists() else {}
