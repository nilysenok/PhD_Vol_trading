"""`--leaves --cand H1-5.VOL`: повтор уже открытой версии VOL (27 моделей цепочки × 3 вида = 81 модель) для записи числа деревьев и листьев.

Условия: результат ворот VOL уже записан (версия открыта; новых открытий нет); ряд, пересчитанный тем же проходом `lgbm_h1f.pipe.run`, обязан совпасть с сохранённым
`data/regen/gl3v_lgbm/h1f/H1-5.VOL.full.*` (зёрна, части, ряд s0) ПОБИТНО — иначе ошибка и ничего не пишется. Сохранённые ряды и результат VOL не перезаписываются
(читаются). Читает панель и признаки объёма с предикатом даты < 2026-03-02; бары не читаются (набор «объём»). `LISTYA.csv` создаётся один раз.
Счёт идёт по единицам (зерно × {цепочка, TR}) с записью в каталог возобновления: команда, оборванная на лимите времени, продолжается повторным запуском.
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h1f import devcmp
from models_v2.gl3v.lgbm_h1f import gate as g1f
from models_v2.gl3v.lgbm_h1f.vorota import Refusal
from models_v2.gl3v.lgbm_h1g import closure, leaves, runner, spec


def saved_parts(path) -> dict:
    """Части сохранённого полного ряда: {часть: {зерно: кадр}} (из `<кандидат>.full.parts.parquet`)."""
    d = pd.read_parquet(path)
    return {part: {int(s): g.drop(columns=["part", "seed"]) for s, g in x.groupby("seed")} for part, x in d.groupby("part")}


def _pair(a: pd.DataFrame, b: pd.DataFrame) -> tuple:
    """(ключи равны, max |Δ ln f|, побитно) двух рядов (date, ticker, f)."""
    a, b = (x.sort_values(["ticker", "date"]).reset_index(drop=True) for x in (a, b))
    if len(a) != len(b) or not all(np.array_equal(a[k].to_numpy(), b[k].to_numpy()) for k in ("ticker", "date")):
        return False, float("nan"), False
    av, bv = a["f"].to_numpy(float), b["f"].to_numpy(float)
    return True, float(np.abs(np.log(av) - np.log(bv)).max()), bool(np.array_equal(av, bv))


def diff_saved(mine: dict, pr: pd.DataFrame, p: dict, seeds: tuple = spec.SEEDS) -> dict:
    """Сверка пересчитанного прохода с сохранёнными рядами: части (`devcmp.diff`), ряд каждого зерна и ряд s0 (геометрическое среднее)."""
    d = devcmp.diff(mine, saved_parts(p["parts"]))
    per, geo = g1f._frames(mine, pr)
    worst, keys_equal, bitwise = d["max_dln_f"], d["keys_equal"], d["bitwise"]
    for a, path in [(geo, p["series"])] + [(per[s], p["seed"](s)) for s in seeds]:
        k, m, b = _pair(a, pd.read_parquet(path))
        keys_equal, bitwise, worst = keys_equal and k, bitwise and b, worst if m != m else max(worst, m)
    return {"ok": bool(keys_equal and bitwise and worst == 0.0), "max_dln_f": worst, "keys_equal": keys_equal, "bitwise": bitwise, "parts": d["parts"]}


def run(name: str, env, out: Path | None = None, docs: Path | None = None, threads: int = 3, cache: Path | None = None, sha: str | None = None) -> dict:
    """`out` — каталог сохранённых рядов (чтение), `docs` — куда писать LISTYA, `cache` — каталог возобновления (по умолчанию в `data/regen/gl3v_lgbm/h1g`)."""
    c = spec.cand(name)
    if c.bars:
        raise Refusal(f"{name}: листья кандидата с диапазоном записывает сам --gate")
    out, docs = Path(out or spec.VOL_OUT), Path(docs or spec.DOCS)
    p = spec.paths(c, out, docs, out)
    if not Path(p["res_csv"]).is_file():
        raise Refusal(f"{name}: результата ворот нет — версия не открыта")
    if Path(p["listya"]).exists():
        raise Refusal(f"{p['listya']} уже есть; не перезаписывается")
    cache = Path(cache or spec.OUT / f"{name}.LEAVES_PROGRESS")
    t0 = time.time()
    inp, F = env.inputs(c)
    print(f"входы прочитаны за {time.time() - t0:.0f} с", file=sys.stderr, flush=True)
    mine, rs = runner.run(c, inp, F, env.spec(), env.years, threads, cache, sha or closure.code_sha())
    d = diff_saved(mine, inp[0], p)
    if not d["ok"]:
        raise RuntimeError(f"пересчитанный ряд {name} не совпал с сохранённым: keys_equal={d['keys_equal']}, bitwise={d['bitwise']}, max|Δ ln F|={d['max_dln_f']}")
    Path(p["listya"]).write_text(leaves.to_csv(rs), encoding="utf-8")
    shutil.rmtree(cache, ignore_errors=True)
    return {**d, "rows": len(rs), "means": leaves.means(rs), "summary": leaves.summary(rs), "reads": getattr(env, "reads", [])}
