"""h1 `H1-N.OBA.P`, шаг 2026: тот же код, что шаги 2022–2025 (`lgbm_nh1.steps`: цепочка и TR, K1p, ансамбль ½ + ½ по зёрнам 42–44, геометрическое среднее).

Поправка K1p по закрытым ES-блокам прежних шагов (PIT-накопление), поэтому шаг 2026 нельзя считать отдельно от истории: пересчитываются все десять шагов 2017–2026, а ряд 2017–2025 сверяется с рядом ворот
(первая попытка — только годы 2025–2026 — дала расхождение 0,25 по ln F: поправка видела только два ES-блока; отказ записан в `P26_ABORT.h1.1.txt`, число 2026 не печаталось).
`warm(seed)` обучает единицы одного зерна в кэш (три процесса по зёрнам параллельно); `run` собирает ряд из кэша, недостающее доучивает.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_nhp26 import guard, spec

KEY = "p26-h1-v2"
YEARS = spec.Y_PERIOD  # 2017–2026


def _inputs(root: Path):
    from models_v2.gl3v.lgbm_h1f import pipe
    from models_v2.gl3v.lgbm_nh1 import design, env as E, spec as S1, support
    env = E.Env("full", Path(root))
    inp, F = env.inputs(S1.BASE)  # панель и бары: предикат даты < 2026-02-04 при чтении, отказ при дате позже
    pr = guard.check_dates(inp[0], "панель h1")
    al = env.support(pr)
    support.check_pit(al)
    inp_v, X = design.apply("P", inp, pipe.matrix(S1.BASE, inp, F), al)
    return env, pr, inp_v, X


def warm(seed: int, root: Path = spec.EXT, threads: int = 3, cache: Path | None = None) -> None:
    """Единицы зерна (цепочка и TR) за годы 2017–2026 → кэш; ряды не собираются и не оцениваются."""
    from models_v2.gl3v.lgbm_h1f import pipe
    from models_v2.gl3v.lgbm_nh1 import steps
    env, _, inp_v, X = _inputs(root)
    sp = env.spec()
    steps._unit(cache, KEY, f"s{seed}.chain", lambda: pipe.chain(inp_v, X, sp, seed, threads, YEARS))
    steps._unit(cache, KEY, f"s{seed}.tr", lambda: steps.tr(inp_v, X, sp, seed, threads, YEARS, True))


def run(root: Path = spec.EXT, threads: int = 3, cache: Path | None = None) -> dict:
    from models_v2.gl3v.lgbm_h1a import metrics
    from models_v2.gl3v.lgbm_nh1 import steps
    t0 = time.time()
    env, pr, inp_v, X = _inputs(root)
    mine = steps.run(inp_v, X, env.spec(), YEARS, threads, True, cache, KEY)
    geo = metrics.geo(mine["ens"]).merge(pr[["date", "ticker", "tp"]], on=["date", "ticker"], how="left", validate="one_to_one")
    guard.check_dates(geo, "ряд h1 шагов 2017–2026")
    gate = pd.read_parquet(spec.REG / spec.VERSIONS["h1"][2], filters=[("date", "<", pd.Timestamp("2026-01-01"))])
    part, m26 = guard.split_year(geo)
    mx = guard.sverka(part, gate, what="h1 шаги 2017–2025 (пересчёт = ряд ворот)")
    final = geo[["date", "ticker", "rv", "f", "tp"]]
    return {"h1": {"frames": [final], "col": "f", "mx": mx, "info": {"строк_2026": int(len(m26)), "дат_2026": int(m26["date"].nunique()), "секунд": round(time.time() - t0)}}}
