"""`--dev-equal`: полный конвейер кандидата, ограниченный dev (шаги 2017–2021, данные date ≤ 2021-12-31 предикатом при чтении),
и побитная сверка с проверенными dev-рядами H1A / H1B. Успех (ключи равны, max |Δ ln F| = 0, М17 dev ансамбля = записанному ±5e-7) пишет
файл-отметку `data/regen/gl3v_lgbm/h1f/<кандидат>.DEV_EQUAL.json` с sha замыкания кода; без неё `--gate` отказывает.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from models_v2.gl3v.lgbm_h1f import closure, devcmp, pipe, spec


def run(name: str, env, out: Path | None = None, threads: int = 3, sha: str | None = None) -> dict:
    c, out = spec.cand(name), Path(out or spec.OUT)
    sha = sha or closure.code_sha()
    t0 = time.time()
    inp, F = env.inputs(c)
    mine = pipe.run(c, inp, F, env.spec(), env.years, threads)
    d = devcmp.diff(mine, env.saved(c))
    m17 = devcmp.m17_dev_of(mine["ens"])
    ok = bool(d["ok"] and d["max_dln_f"] == 0.0 and abs(m17 - c.m17_dev) <= spec.TOL_DEV)
    res = {"candidate": name, "code_sha256": sha, "ok": ok, "max_dln_f": d["max_dln_f"], "parts": d["parts"], "keys_equal": d["keys_equal"],
           "bitwise": d["bitwise"], "m17_dev": m17, "m17_dev_expected": c.m17_dev, "n_rows": int(len(inp[0])), "wall_s": time.time() - t0,
           "reads": getattr(env, "reads", [])}
    if ok:
        p = spec.paths(c, out)["mark"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return res
