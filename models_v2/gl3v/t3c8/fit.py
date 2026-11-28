"""T3, цикл 8 (Р5-LGB): ступени h = 22 (L1 слой уровня, SM сглаживание, LM долгая память, QO цель QLIKE) и h = 1 (P1 PIT-слой вместо K1p, W1 веса по возрасту).

Карточка `docs/otchety/gl3v/T3/C8/C8_CARD.md`. Основы: h = 22 — `T3c3.NOES` (3 зерна) и `T3c3.F3`; h = 1 — `T3c2.RG4` (K1p) и `T3c2.F2` (dev), `T3c5.RG4f.full`, `T3c5.F2f.full` (full).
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

from models_v2.gl3v.common import data, reestr
from models_v2.gl3v.kal import pit
from models_v2.gl3v.t3 import c2core, c2final, core, eng, keys, post
from models_v2.gl3v.t3c3 import fit as f3
from models_v2.gl3v.t3c5 import fit as f5
from models_v2.gl3v.t3c8 import layers as lay
from models_v2.gl3v.t3c8 import train

SEEDS = (42, 43, 44)
OUT, DOC = core.OUT, core.ROOT / "docs/otchety/gl3v/T3/C8"
CARD = DOC / "C8_CARD.md"
CODE = eng.code_sha(__file__, lay.__file__, train.__file__, pit.__file__, f3.__file__, f5.__file__, c2core.__file__, eng.__file__, core.__file__, post.__file__, c2final.__file__)
# ступень: (id рядов, id среднего, h)
STEP = {"L1": ("T3c8.L1", "T3c8.L1av", 22), "SM": ("T3c8.SM", "T3c8.SMav", 22), "LM": ("T3c8.LM", "T3c8.LMav", 22), "QO": ("T3c8.QO", "T3c8.QOav", 22),
        "P1": ("T3c8.P1", "T3c8.P1av", 1), "W1": ("T3c8.W1", "T3c8.W1av", 1)}
POST = ("L1", "SM")  # слои над сохранённым рядом основы, без обучения
RAW = {"P1": "T3c8.P1raw"}  # сырой ряд (без K1p и без слоя) — служебный, регистрируется
PARAMS = {"L1": {"layer": "KL1", "min_pairs": pit.MIN_PAIRS}, "SM": {"hl": lay.HL_SM}, "LM": {"mem": [list(m) for m in lay.MEM], "min": lay.MEM_MIN},
          "QO": {"clip": lay.QCLIP, "max_delta_step": lay.MAX_STEP}, "P1": {"layer": "KL1", "min_pairs": pit.MIN_PAIRS}, "W1": {"half": lay.AGE_HALF_H1}}


def base_name(h: int, scope: str, kind: str, seed: int = 0) -> str:
    """Имя файла ряда основы: kind = 'seed' (зерно) | 'avg' (геометрическое среднее зёрен)."""
    if h == 22:
        a, b = ("T3c3.NOES", "T3c3.F3")
        sfx = ".full" if scope == "full" else ""
        return f"{a}{sfx}.h22.s{seed}" if kind == "seed" else f"{b}{sfx}.h22.s0"
    a, b = ("T3c2.RG4", "T3c2.F2") if scope == "dev" else ("T3c5.RG4f.full", "T3c5.F2f.full")
    return f"{a}.h1.s{seed}" if kind == "seed" else f"{b}.h1.s0"


def sha_file(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def base_sha(step: str, scope: str) -> str:
    """sha входов ступени-слоя: файлы зёрен основы (ключ кэша = входы + код)."""
    h = STEP[step][2]
    return hashlib.sha256("".join(sha_file(OUT / f"{base_name(h, scope, 'seed', s)}.parquet") for s in SEEDS).encode()).hexdigest() if step in POST else ""


def spec_of(step: str, scope: str) -> dict:
    return json.loads(train.spec_json(step, scope))


def key_of(step: str, scope: str) -> str:
    return eng.spec_sha({**spec_of(step, scope), "_c8": step, "_scope": scope, "_p": PARAMS[step], "_base": base_sha(step, scope)}, STEP[step][2], SEEDS)


def ids(scope: str) -> list:
    sfx = ".full" if scope == "full" else ""
    out = []
    for st, (a, b, h) in STEP.items():
        out += [(a + sfx, st, h, "")] + ([(RAW[st] + sfx, st, h, "raw")] if st in RAW else []) + [(b + sfx, st, h, "av")]
    return out


def _check_steps(scope: str, steps: tuple) -> None:
    bad = [s for s in steps if s not in STEP]
    if bad:
        raise SystemExit(f"неизвестные ступени {bad}; допустимы {list(STEP)} — ничего не записано")
    if scope != "full":
        return
    from models_v2.gl3v.t3c8 import report
    try:
        acc = report.accepted()
    except Exception as e:
        raise SystemExit(f"full: принятые на dev ступени не определены ({type(e).__name__}) — ничего не записано")
    no = [s for s in steps if not acc.get(s)]
    if no:
        raise SystemExit(f"full: ступени {no} не приняты на dev — ничего не записано")


def register(scope: str, steps: tuple, path=reestr.REESTR) -> None:
    """Регистрация до расчёта (повтор — не ошибка); для full — только принятые на dev."""
    _check_steps(scope, steps)
    have = {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg"}
    todo = [("T3c8.CARD", sha_file(CARD), "карточка цикла 8 (LightGBM); не конфигурация", 22)] if scope == "dev" else []
    todo += [(i, key_of(st, scope) + sfx, f"{st} {scope}" + (" служебный сырой ряд" if sfx == "raw" else ""), h) for i, st, h, sfx in ids(scope) if st in steps]
    for i, key, note, h in todo:
        if (i, str(h)) not in have:
            reestr.register(i, "T3", "8", scope if i != "T3c8.CARD" else "dev", CODE, key, note, path, h=h)


def registered(cfg: str, h: int, key: str, path=reestr.REESTR) -> None:
    r = [x for x in reestr.read(path) if x["kind"] == "reg" and x["id"] == cfg and x["h"] == str(h)]
    if not r or r[0]["params_sha"] != key or r[0]["code_sha"] != CODE:
        raise SystemExit(f"{cfg}: не зарегистрирован, ключ или код не совпал — расчёт не начат")


def with_tp(df: pd.DataFrame, h: int, scope: str) -> pd.DataFrame:
    """Добавляет tp = дата цели t⁺ из панели scope (порядок строк сохраняется); пропуск — ошибка."""
    P = data.load(scope)[["date", "ticker", f"tp{h}"]].rename(columns={f"tp{h}": "tp"})
    out = df[["date", "ticker", "rv", "f"]].merge(P, on=["date", "ticker"], how="left", validate="one_to_one")
    assert out["tp"].notna().all() and len(out) == len(df), "t⁺ не найдено"
    return out


def apply_post(step: str, seed: int, scope: str):
    """Ряд ступени-слоя: основа (зерно) → слой; возвращает (кадр date, ticker, rv, f; метаданные)."""
    h = STEP[step][2]
    base = pd.read_parquet(OUT / f"{base_name(h, scope, 'seed', seed)}.parquet")
    if step == "L1":
        fr = lay.level_layer(with_tp(base, h, scope))
        c = fr["f"].to_numpy(float) / base["f"].to_numpy(float)
        return fr[["date", "ticker", "rv", "f"]], {"c_min": float(c.min()), "c_max": float(c.max()), "c_mean": float(c.mean())}
    return lay.smooth_lnf(base[["date", "ticker", "rv", "f"]]), {"hl": lay.HL_SM}


def forecast(step: str, seed: int, scope: str):
    """(кадр ряда, метаданные, сырой кадр P1 или None)."""
    if step in POST:
        fr, meta = apply_post(step, seed, scope)
        return fr, meta, None
    if step in ("LM", "QO"):
        fc, steps, nf = train.forecast22(step, seed, scope)
        return fc, {"steps": steps, "n_features": nf}, None
    fc, es, steps = train.forecast1(step, seed, scope)
    if step == "P1":
        return lay.level_layer(with_tp(fc, 1, scope))[["date", "ticker", "rv", "f"]], {"steps": steps}, fc
    return fc, {"steps": steps}, None


def run_series(step: str, seed: int, scope: str) -> None:
    a, _, h = STEP[step]
    cfg = a + (".full" if scope == "full" else "")
    pq, js = OUT / f"{cfg}.h{h}.s{seed}.parquet", OUT / f"{cfg}.h{h}.s{seed}.json"
    if seed not in SEEDS:
        raise SystemExit(f"зерно {seed} не объявлено")
    keys.refuse_overwrite(pq, js)
    registered(cfg, h, key_of(step, scope))
    raw_cfg = RAW.get(step, "") + (".full" if scope == "full" and step in RAW else "")
    if step in RAW:
        keys.refuse_overwrite(OUT / f"{raw_cfg}.h{h}.s{seed}.parquet")
        registered(raw_cfg, h, key_of(step, scope) + "raw")
    fr, meta, raw = forecast(step, seed, scope)
    assert np.isfinite(fr["f"]).all() and (fr["f"] > 0).all()
    info = {"cfg": cfg, "h": h, "seed": seed, "step": step, "scope": scope, "lightgbm": lgb.__version__, "code_sha": CODE, "data_sha": keys.data_sha(),
            "params": PARAMS[step], "base_sha": base_sha(step, scope), **meta}
    if raw is not None:
        raw.to_parquet(OUT / f"{raw_cfg}.h{h}.s{seed}.parquet")
    fr.to_parquet(pq)
    js.write_text(json.dumps(info, indent=1, ensure_ascii=False, default=float))


def geo_avg(step: str, scope: str) -> None:
    a, b, h = STEP[step]
    sfx = ".full" if scope == "full" else ""
    registered(b + sfx, h, key_of(step, scope) + "av")
    p = OUT / f"{b + sfx}.h{h}.s0.parquet"
    keys.refuse_overwrite(p)
    c2final.geo([pd.read_parquet(OUT / f"{a + sfx}.h{h}.s{s}.parquet") for s in SEEDS]).to_parquet(p)
    assert np.isfinite(pd.read_parquet(p)["f"]).all()
