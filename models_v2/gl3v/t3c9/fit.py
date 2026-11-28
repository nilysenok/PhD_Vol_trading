"""T3, цикл 9 (Р5-LGB22), h = 22: ступени AG, MK, LV и их контроли к2; регистрация до расчёта, ключ кэша, запись рядов.

Карточка `docs/otchety/gl3v/T3/C9/C9_CARD.md` (раздел h22). Основа — `T3c3.NOES` (3 зерна) и `T3c3.F3`; full — `T3c3.NOES.full`, `T3c3.F3.full`.
Закрытые модули только импортируются. Расчёт дольше минуты — через `common.zapusk`. После регистрации этот файл не правится.
"""
from __future__ import annotations
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t3 import c2core, c2final, core, eng, keys
from models_v2.gl3v.t3c3 import fit as f3
from models_v2.gl3v.t3c9 import feats, train

H, SEEDS, CTRL_SEED = 22, (42, 43, 44), 42
OUT, DOC = core.OUT, core.ROOT / "docs/otchety/gl3v/T3/C9"
CARD = DOC / "C9_CARD.md"
CODE = eng.code_sha(__file__, feats.__file__, train.__file__, f3.__file__, c2core.__file__, eng.__file__, core.__file__, c2final.__file__)
STEP = {"AG": ("T3c9.AG", "T3c9.AGav"), "MK": ("T3c9.MK", "T3c9.MKav"), "LV": ("T3c9.LV", "T3c9.LVav")}
CTRL = {"AG": "T3c9.AGk", "MK": "T3c9.MKk", "LV": "T3c9.LVk"}
PARAMS = {"AG": {"near": list(feats.NEAR), "far": list(feats.FAR), "w": [5, 17, 22]}, "MK": {"cols": list(feats.MK_COLS), "win": [5, 22]},
          "LV": {"cols": list(feats.LV_COLS), "win": [list(w) for w in feats.LV_WIN], "gap": 22}}
CPARAMS = {"seed": feats.CTRL_SEED, "n": feats.CTRL_N, "first": feats.CTRL_FIRST, "model_seed": CTRL_SEED}


def base_name(scope: str, kind: str, seed: int = 0) -> str:
    sfx = ".full" if scope == "full" else ""
    return f"T3c3.NOES{sfx}.h22.s{seed}" if kind == "seed" else f"T3c3.F3{sfx}.h22.s0"


def sha_file(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def key_of(step: str, scope: str, ctrl: bool = False) -> str:
    """Ключ: спецификация основы, параметры ступени, область, данные, код ступени входит в `code_sha` строки реестра (Д5)."""
    return eng.spec_sha({**f3.noes_spec(), "_c9": step, "_scope": scope, "_p": PARAMS[step], "_ctrl": CPARAMS if ctrl else None}, H, SEEDS)


def ids(scope: str) -> list:
    """(id, ступень, вид): '' — ряды зёрен, 'av' — среднее, 'ctrl' — контроль к2 (только dev)."""
    sfx = ".full" if scope == "full" else ""
    out = []
    for st, (a, b) in STEP.items():
        out += [(a + sfx, st, ""), (b + sfx, st, "av")] + ([(CTRL[st], st, "ctrl")] if scope == "dev" else [])
    return out


def _check_steps(scope: str, steps: tuple) -> None:
    bad = [s for s in steps if s not in STEP]
    if bad:
        raise SystemExit(f"неизвестные ступени {bad}; допустимы {list(STEP)} — ничего не записано")
    if scope == "full":
        from models_v2.gl3v.t3c9 import report
        try:
            acc = report.accepted()
        except Exception as e:
            raise SystemExit(f"full: принятые на dev ступени не определены ({type(e).__name__}) — ничего не записано")
        no = [s for s in steps if not acc.get(s)]
        if no:
            raise SystemExit(f"full: ступени {no} не приняты на dev — ничего не записано")


def register(scope: str, steps: tuple, path=reestr.REESTR) -> None:
    """Регистрация до расчёта (повтор — не ошибка); full — только принятые на dev (с контролем (е))."""
    _check_steps(scope, steps)
    have = {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg"}
    todo = [("T3c9.CARD", sha_file(CARD), "карточка цикла 9, раздел h22 (LightGBM); не конфигурация")] if scope == "dev" else []
    todo += [(i, key_of(st, scope, k == "ctrl") + k, f"{st} {scope} {k}".strip()) for i, st, k in ids(scope) if st in steps]
    for i, key, note in todo:
        if (i, str(H)) not in have:
            reestr.register(i, "T3", "9", scope if i != "T3c9.CARD" else "dev", CODE, key, note, path, h=H)


def registered(cfg: str, key: str, path=reestr.REESTR) -> None:
    r = [x for x in reestr.read(path) if x["kind"] == "reg" and x["id"] == cfg and x["h"] == str(H)]
    if not r or r[0]["params_sha"] != key or r[0]["code_sha"] != CODE:
        raise SystemExit(f"{cfg}: не зарегистрирован, ключ или код не совпал — расчёт не начат")


def run_series(step: str, seed: int, scope: str) -> None:
    a = STEP[step][0] + (".full" if scope == "full" else "")
    pq, js = OUT / f"{a}.h{H}.s{seed}.parquet", OUT / f"{a}.h{H}.s{seed}.json"
    if seed not in SEEDS:
        raise SystemExit(f"зерно {seed} не объявлено")
    keys.refuse_overwrite(pq, js)
    registered(a, key_of(step, scope) + "")
    fr, meta, nf = train.forecast(step, seed, scope)
    assert np.isfinite(fr["f"]).all() and (fr["f"] > 0).all()
    info = {"cfg": a, "h": H, "seed": seed, "step": step, "scope": scope, "lightgbm": lgb.__version__, "code_sha": CODE, "data_sha": keys.data_sha(),
            "params": PARAMS[step], "n_features": nf, "steps": meta}
    fr.to_parquet(pq)
    js.write_text(json.dumps(info, indent=1, ensure_ascii=False, default=float))


def geo_avg(step: str, scope: str) -> None:
    a, b = STEP[step]
    sfx = ".full" if scope == "full" else ""
    registered(b + sfx, key_of(step, scope) + "av")
    p = OUT / f"{b + sfx}.h{H}.s0.parquet"
    keys.refuse_overwrite(p)
    fr = [pd.read_parquet(OUT / f"{a + sfx}.h{H}.s{s}.parquet")[["date", "ticker", "rv", "f"]] for s in SEEDS]
    c2final.geo(fr).to_parquet(p)
    assert np.isfinite(pd.read_parquet(p)["f"]).all()


def ctrl_lags(step: str, scope: str = "dev") -> list:
    """Лаги к2: AG и LV — по числу строк самой короткой бумаги пар h22, MK — по числу дат панели."""
    pr, _, _ = train.inputs(scope)
    n = train.panel(scope)["date"].nunique() if step == "MK" else int(pr.groupby("ticker").size().min())
    return feats.lags(n)


def run_control(step: str) -> None:
    """Контроль к2 (dev, зерно 42): 20 реализаций сдвига, каждая переобучается; один ряд `T3c9.<id>k.h22.s42.parquet` (столбец lag) и json."""
    c = CTRL[step]
    pq, js = OUT / f"{c}.h{H}.s{CTRL_SEED}.parquet", OUT / f"{c}.h{H}.s{CTRL_SEED}.json"
    keys.refuse_overwrite(pq, js)
    registered(c, key_of(step, "dev", True) + "ctrl")
    lg = ctrl_lags(step)
    parts = [train.forecast(step, CTRL_SEED, "dev", lag=g)[0][["date", "ticker", "rv", "f"]].assign(lag=g) for g in lg]
    pd.concat(parts, ignore_index=True).to_parquet(pq)
    js.write_text(json.dumps({"cfg": c, "step": step, "lags": lg, "seed": CTRL_SEED, "code_sha": CODE, "data_sha": keys.data_sha(), "params": CPARAMS}, indent=1))
