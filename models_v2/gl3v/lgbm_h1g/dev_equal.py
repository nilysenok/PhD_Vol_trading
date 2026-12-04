"""`--dev-equal`: полный конвейер кандидата с диапазоном, ограниченный dev (шаги 2017–2021, данные date ≤ 2021-12-31 предикатом при чтении, бары begin < 2021-12-31),
и побитная сверка с проверенными dev-рядами H1A / H1B. Успех (ключи равны, max |Δ ln F| = 0, М17 dev ансамбля = записанному ±5e-7) пишет файл-отметку
`data/regen/gl3v_lgbm/h1g/<кандидат>.DEV_EQUAL.json` с sha замыкания кода; без неё `--gate` отказывает.

То же, что `lgbm_h1f.dev_equal.run` (критерии и поля отметки те же), но проход идёт по единицам (`runner`) с возобновлением: команда, оборванная на лимите времени,
продолжается повторным запуском; каталог возобновления привязан к sha кода и удаляется после успеха.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

from models_v2.gl3v.lgbm_h1f import devcmp
from models_v2.gl3v.lgbm_h1g import closure, runner, spec


def run(name: str, env, out: Path | None = None, threads: int = 3, sha: str | None = None, cache: Path | None = None) -> dict:
    c, out = spec.cand(name), Path(out or spec.OUT)
    sha, cache = sha or closure.code_sha(), Path(cache or out / f"{name}.DEV_PROGRESS")
    t0 = time.time()
    inp, F = env.inputs(c)
    print(f"входы прочитаны за {time.time() - t0:.0f} с", file=sys.stderr, flush=True)
    mine, _ = runner.run(c, inp, F, env.spec(), env.years, threads, cache, sha)
    d = devcmp.diff(mine, env.saved(c))
    m17 = devcmp.m17_dev_of(mine["ens"])
    ok = bool(d["ok"] and d["max_dln_f"] == 0.0 and abs(m17 - c.m17_dev) <= spec.S.TOL_DEV)
    res = {"candidate": name, "code_sha256": sha, "ok": ok, "max_dln_f": d["max_dln_f"], "parts": d["parts"], "keys_equal": d["keys_equal"],
           "bitwise": d["bitwise"], "m17_dev": m17, "m17_dev_expected": c.m17_dev, "n_rows": int(len(inp[0])), "wall_s": time.time() - t0,
           "reads": [list(r) for r in getattr(env, "reads", [])]}
    if ok:
        p = spec.paths(c, out)["mark"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        shutil.rmtree(cache, ignore_errors=True)
    return res
