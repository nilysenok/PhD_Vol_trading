"""`--dev-equal`: dev-ряд версии (код пакета) = ряд диагностики аналитика до 1e-12 по ln F на трёх зёрнах и ансамбле; М17 dev, база и тест 2019 замороженный = записанным.

Успех (ключи равны, max |Δ ln F| ≤ 1e-12, М17 dev 0,361472 и базы 0,369363, тест 2019 0,386889 и базы 0,404545, М17 пакета = М17 диагностики до 1e-12) пишет dev-ряд версии
и отметку `DEV_EQUAL_OK.H5-7.SREZ.json` с sha замыкания кода; без неё `--gate` отказывает. После отметки код не правится. Ансамбль — среднее ln G по зёрнам.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5a import closure, dev, diagref, read, spec


def compare(S: pd.DataFrame, ref: list) -> dict:
    """Сверка с эталоном: ключи, max |Δ ln G| по зёрнам и ансамблю."""
    per, mine, theirs = {}, [], []
    keys = True
    for s, r in zip(spec.SEEDS, ref):
        keys &= len(r) == len(S) and bool((r["date"].to_numpy() == S["date"].to_numpy()).all() and (r["ticker"].to_numpy() == S["ticker"].to_numpy()).all())
        if not keys:
            break
        a, b = S[f"G_s{s}"].to_numpy(float), r["G"].to_numpy(float)
        per[s] = dev.lnmax(a, b)
        mine.append(np.log(a)), theirs.append(np.log(b))
    ens = float(np.max(np.abs(np.mean(mine, axis=0) - np.mean(theirs, axis=0)))) if keys else float("nan")
    return {"keys_equal": keys, "per_seed": per, "ensemble": ens, "max": max([*per.values(), ens]) if keys else float("nan")}


def verdict(r: dict, c: dict, ref: dict) -> list:
    """Причины неуспеха (пусто — отметку можно писать)."""
    bad = []
    if not c["keys_equal"]:
        return ["ключи dev-ряда пакета ≠ ключам ряда диагностики"]
    if not c["max"] <= spec.DEV_TOL:
        bad.append(f"max |Δ ln F| = {c['max']!r} > {spec.DEV_TOL}")
    for name, got, ans, tol in (("М17 dev версии", r["m17_dev"], spec.REF_DEV, spec.M17_TOL), ("М17 dev базы", r["m17_dev_base"], spec.REF_DEV_BASE, 1e-9),
                                ("тест 2019 версии", r["t19"], spec.REF_T19, spec.M17_TOL), ("тест 2019 базы", r["t19_base"], spec.REF_T19_BASE, spec.M17_TOL)):
        if not abs(got - ans) <= tol:
            bad.append(f"{name} {got:.7f} ≠ известному {ans} (допуск {tol})")
    for k in ("m17_dev", "m17_dev_base", "t19", "t19_base"):
        if not abs(r[k] - ref[k]) <= spec.DEV_TOL:
            bad.append(f"{k}: пакет {r[k]!r} ≠ диагностика {ref[k]!r}")
    return bad


def write_marker(paths: spec.Paths, m: dict) -> None:
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    tmp = paths.marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, paths.marker)


def main(paths: spec.Paths, ref_fn=diagref.reference, sha: str | None = None) -> int:
    t0, sha, log = time.time(), sha or closure.code_sha(), []
    try:
        r = dev.run(paths, log)
    except read.Refusal as e:
        print(f"отказ: {e}; отметка не записана")
        return 1
    S = dev.series_of(r["dev"])
    ref = ref_fn(paths)
    c = compare(S, ref["dev"])
    print(f"dev-equal {spec.NAME}: строк {len(S)}, ключи равны: {c['keys_equal']}; max |Δ ln F| по зёрнам {c['per_seed']}, ансамбль {c['ensemble']!r}")
    print(f"М17 dev версии {r['m17_dev']:.6f} (диагностика {ref['m17_dev']:.6f}, карточка {spec.REF_DEV}), базы {r['m17_dev_base']:.6f} (ref {spec.REF_DEV_BASE:.6f}); "
          f"тест 2019 заморожен {r['t19']:.6f} (диагностика {ref['t19']:.6f}, ожидается {spec.REF_T19}), база {r['t19_base']:.6f} (ожидается {spec.REF_T19_BASE}); sha кода {sha}")
    bad = verdict(r, c, ref)
    if bad:
        print("отказ: " + "; ".join(bad) + "; отметка не записана")
        return 1
    dev.write_parquet(S, paths.dev_series)
    write_marker(paths, {"status": "OK", "candidate": spec.NAME, "code_sha256": sha, "max_abs_dlnF": c["max"], "per_seed": {str(k): v for k, v in c["per_seed"].items()},
                         "dev_series_sha256": hashlib.sha256(paths.dev_series.read_bytes()).hexdigest(),
                         "ensemble": c["ensemble"], "rows": len(S), "m17_dev": r["m17_dev"], "m17_dev_base": r["m17_dev_base"], "t19_frozen": r["t19"],
                         "t19_frozen_base": r["t19_base"], "diag_sha256": ref["files"], "reads": log, "seconds": round(time.time() - t0, 1),
                         "written": time.strftime("%Y-%m-%d %H:%M:%S")})
    print(f"отметка записана: {paths.marker}")
    return 0
