"""T3, цикл 4: спецификации, ключи, регистрация и расчёт ступеней NR2 (h = 22), SHR (h = 22), FS (h = 1). Карточка `T3/C4/C4_CARD.md`.

NR2: NOES цикла 3 + регуляризация RG2 (min_child ×4, reg_lambda 10) на всех шагах 2017–2026; n = n_json, без остановки.
FS: база h = 1 цикла 2 (M1 + RG4, ES, K1p); внутри шага — отбор FS_K признаков по gain первой модели (fit-часть, ES как у базы), вторая модель на отобранных.
SHR: post-hoc на F3 (см. shr.py). Закрытые `t3/*`, `t3c3/*` только импортируются. Расчёт дольше минуты — через `common.zapusk`.
"""
from __future__ import annotations
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr, wf
from models_v2.gl3v.t3 import c2core, core, eng, keys, post
from models_v2.gl3v.t3c3 import fit as f3
from models_v2.gl3v.t3c4 import shr

SEEDS, FS_K = (42, 43, 44), 60
OUT, DOC = core.OUT, core.ROOT / "docs/otchety/gl3v/T3/C4"
CARD, CH1 = DOC / "C4_CARD.md", core.ROOT / "docs/otchety/gl3v/T3/C2/chain_h1.json"
CODE = eng.code_sha(__file__, shr.__file__, f3.__file__, c2core.__file__, eng.__file__, core.__file__, post.__file__)
# (id серий по зёрнам, id среднего, h, ступень)
STEP = {"NR2": ("T3c4.NR2", "T3c4.NR2av", 22), "FS": ("T3c4.FS", "T3c4.FSav", 1), "SHR": ("T3c4.SHR", None, 22)}
BASE = {"NR2": ("T3c3.NOES", "T3c3.F3"), "FS": ("T3c2.RG4", "T3c2.F2"), "SHR": ("T3c3.F3", "T3c3.F3")}  # (по зёрнам, итог): с ними сравнивается ступень


def nr2_spec() -> dict:
    base = f3.noes_spec()
    return {**base, "hp_by_year": {str(Y): c2core.RG["RG2"](c2core.eff_hp(base, 22, Y)) for Y in range(2017, 2027)}}


def fs_spec() -> dict:
    s = json.loads(CH1.read_text())["spec"]
    return {**s, "fs_topk": FS_K}


def key_of(step: str, scope: str) -> str:
    spec = {"NR2": nr2_spec, "FS": fs_spec, "SHR": lambda: {"B_LO": shr.B_LO, "MIN_T": shr.MIN_T, "MIN_PAIRS": shr.MIN_PAIRS, "base": "T3c3.F3"}}[step]()
    return eng.spec_sha({**spec, "_c4": step, "_scope": scope}, STEP[step][2], SEEDS)


def ids(scope: str) -> list:
    sfx = ".full" if scope == "full" else ""
    out = []
    for st, (a, b, h) in STEP.items():
        out += [(a + sfx, st, h)] + ([(b + sfx, st, h)] if b else [])
    return out


def _check_steps(scope: str, steps: tuple) -> None:
    """Отказ до любой записи: неизвестная ступень; для full — ступень, не принятая на dev (`report.accepted`)."""
    bad = [s for s in steps if s not in STEP]
    if bad:
        raise SystemExit(f"неизвестные ступени {bad}; допустимы {list(STEP)} — ничего не записано")
    if scope != "full":
        return
    from models_v2.gl3v.t3c4 import report  # отложенный импорт: report импортирует fit
    try:
        acc = report.accepted()
    except Exception as e:  # решение dev не читается — принятие не доказано
        raise SystemExit(f"full: принятые на dev ступени не определены ({type(e).__name__}) — ничего не записано")
    no = [s for s in steps if not acc.get(s)]
    if no:
        raise SystemExit(f"full: ступени {no} не приняты на dev — ничего не записано")


def register(scope: str, steps: tuple) -> None:
    """Регистрация до расчёта; full — только для принятых ступеней (steps)."""
    _check_steps(scope, steps)
    have = {(r["id"], r["h"]) for r in reestr.read() if r["kind"] == "reg"}
    todo = [("T3c4.CARD", hashlib_sha(CARD), "карточка цикла 4 (LightGBM); не конфигурация", 22)] if scope == "dev" else []
    todo += [(i, key_of(st, scope) + ("av" if i.replace(".full", "").endswith("av") else ""), f"{st} {scope}", h) for i, st, h in ids(scope) if st in steps]
    for i, key, note, h in todo:
        if (i, str(h)) not in have:
            reestr.register(i, "T3", "4", scope if i != "T3c4.CARD" else "dev", CODE, key, note, h=h)


def hashlib_sha(p) -> str:
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _registered(cfg: str, h: int, key: str) -> None:
    r = [x for x in reestr.read() if x["kind"] == "reg" and x["id"] == cfg and x["h"] == str(h)]
    if not r or r[0]["params_sha"] != key or r[0]["code_sha"] != CODE:
        raise SystemExit(f"{cfg}: не зарегистрирован, ключ или код не совпал — расчёт не начат")


def fs_select(pr, X, y, off, valid, Y, spec, h, seed) -> np.ndarray:
    """Индексы FS_K признаков с наибольшим gain первой модели (fit-часть шага, ES-блок — только остановка, как у базы); ничьи — по индексу."""
    fit, es, _, _ = eng.make_split(pr, Y, spec)
    fit = fit[valid[fit]]
    m = lgb.LGBMRegressor(**eng._params(spec, h, seed, Y)).fit(X[fit], y[fit], eval_set=[(X[es], y[es])],
                                                                 callbacks=[lgb.early_stopping(core.PATIENCE, verbose=False)])
    g = m.booster_.feature_importance("gain")
    return np.sort(np.lexsort((np.arange(len(g)), -g))[:FS_K])


def run_series(step: str, seed: int, scope: str) -> None:
    cfg = STEP[step][0] + (".full" if scope == "full" else "")
    h = STEP[step][2]
    pq, js = OUT / f"{cfg}.h{h}.s{seed}.parquet", OUT / f"{cfg}.h{h}.s{seed}.json"
    keys.refuse_overwrite(pq, js)
    _registered(cfg, h, key_of(step, scope))
    spec = nr2_spec() if step == "NR2" else fs_spec()
    feat = spec["feat"]
    pr, X, y, off, valid, cols = c2core.matrix2(h, feat, "ln", scope)
    parts, sel = [], {}
    for Y in wf.STEPS[scope]:
        if step == "NR2":
            parts.append(f3.fit_noes(pr, X, y, Y, spec, seed))
        else:
            sel[Y] = fs_select(pr, X, y, off, valid, Y, spec, h, seed)
            parts.append(c2core.fit_one(pr, X[:, sel[Y]], y, off, valid, Y, spec, h, seed))
    fc = pd.concat([q["test"] for q in parts], ignore_index=True)
    if step == "FS":
        fc = post.apply_k("K1p", fc, pd.concat([q["es"] for q in parts], ignore_index=True))
    meta = {"cfg": cfg, "h": h, "seed": seed, "step": step, "spec": spec, "scope": scope, "lightgbm": lgb.__version__, "n_features": len(cols),
            "code_sha": CODE, "data_sha": keys.data_sha(), "steps": [q["meta"] for q in parts],
            "fs_selected": {str(Y): [cols[i] for i in v] for Y, v in sel.items()}}
    fc.to_parquet(pq)
    js.write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=float))


def run_shr(scope: str) -> None:
    """SHR: ряд F3 (dev — `T3c3.F3.h22.s0`, full — `T3c3.F3.full.h22.s0`) → сжатие формы; t⁺ — из панели scope."""
    from models_v2.gl3v.common import data
    cfg = STEP["SHR"][0] + (".full" if scope == "full" else "")
    pq = OUT / f"{cfg}.h22.s0.parquet"
    keys.refuse_overwrite(pq)
    _registered(cfg, 22, key_of("SHR", scope))
    base = pd.read_parquet(OUT / (("T3c3.F3.full" if scope == "full" else "T3c3.F3") + ".h22.s0.parquet"))
    P = data.load(scope)[["date", "ticker", "tp22"]].rename(columns={"tp22": "tp"})
    d = base.assign(date=pd.to_datetime(base["date"])).merge(P, on=["date", "ticker"], how="left")
    assert len(d) == len(base)
    shr.shrink(d)[["date", "ticker", "rv", "f"]].to_parquet(pq)
    print("SHR", scope, "готов", flush=True)


def geo_avg(step: str, scope: str) -> None:
    from models_v2.gl3v.t3 import c2final
    a, b, h = STEP[step]
    sfx = ".full" if scope == "full" else ""
    _registered(b + sfx, h, key_of(step, scope) + "av")
    p = OUT / f"{b + sfx}.h{h}.s0.parquet"
    keys.refuse_overwrite(p)
    c2final.geo([pd.read_parquet(OUT / f"{a + sfx}.h{h}.s{s}.parquet") for s in SEEDS]).to_parquet(p)


def timed(f, *a):
    t = time.time()
    f(*a)
    print(f"{f.__name__} {a}: {time.time() - t:.0f} с", flush=True)
