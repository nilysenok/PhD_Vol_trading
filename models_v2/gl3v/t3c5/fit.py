"""T3, цикл 5 (Р3-LGB5): спецификации, ключи, регистрация и расчёт рядов. Карточка `docs/otchety/gl3v/T3/C5/C5_CARD.md`.

U5 (h5): спецификация S4b `T3-FULL`, но 23 собственных признака вместо 234 (упрощение по правилу (10)).
LT22 (h22): NOES цикла 3 + linear_tree. LT1 (h1): RG4 цикла 2 (+K1p) + linear_tree. RG4f (h1, только full): RG4 цикла 2 на full.
Закрытые `t3/*`, `t3c3/*` только импортируются. Расчёт дольше минуты — через `common.zapusk`. После регистрации этот файл не правится.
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

from models_v2.gl3v.common import data, reestr, wf
from models_v2.gl3v.t3 import c2core, c2final, core, eng, fstage, keys, post, s4
from models_v2.gl3v.t3c3 import fit as f3

SEEDS, LINEAR = (42, 43, 44), {"linear_tree": True, "linear_lambda": 10.0}
OUT, DOC = core.OUT, core.ROOT / "docs/otchety/gl3v/T3/C5"
CARD, CH1 = DOC / "C5_CARD.md", core.ROOT / "docs/otchety/gl3v/T3/C2/chain_h1.json"
CODE = eng.code_sha(__file__, f3.__file__, c2core.__file__, eng.__file__, core.__file__, post.__file__, s4.__file__, fstage.__file__, c2final.__file__)
# (id серий по зёрнам, id среднего, h, области расчёта)
STEP = {"U5": ("T3c5.U5", None, 5, ("dev", "full")), "LT22": ("T3c5.LT22", "T3c5.LT22av", 22, ("dev", "full")),
        "LT1": ("T3c5.LT1", "T3c5.LT1av", 1, ("dev", "full")), "RG4f": ("T3c5.RG4f", "T3c5.F2f", 1, ("full",))}


def hp_ext(spec: dict) -> dict:
    """HP шагов 2022…2026 — покомпонентная медиана выборов 2018–2021 (как `T3-FULL --hp-ext median`); только по dev-таблице."""
    spec = json.loads(json.dumps(spec))
    med = s4.med_hp([spec["hp_by_year"][str(Y)] for Y in range(2018, 2022)])
    if "n_estimators" in med:  # медиана целого — целое (LightGBM отвергает 1568.0)
        med["n_estimators"] = int(round(med["n_estimators"]))
    spec["hp_by_year"].update({str(Y): med for Y in range(2022, 2027)})
    return spec


def spec_of(step: str, scope: str) -> dict:
    if step == "U5":
        s, kind, _ = fstage.final_spec(5)
        assert kind is None
        s = hp_ext(s) if scope == "full" else json.loads(json.dumps(s))
        if scope == "full":  # та же спецификация, что у записанного T3-FULL h5 (без своих догадок)
            assert s == json.loads((OUT / "T3-FULL.h5.s42.json").read_text())["spec"], "U5: HP шагов ≥ 2022 расходятся с T3-FULL"
        return s
    if step == "LT22":
        b = f3.noes_spec()
        return {**b, "hp": {**b["hp"], **LINEAR}}
    s = json.loads(CH1.read_text())["spec"]
    s = {**s, "hp": {**s["hp"], **LINEAR}} if step == "LT1" else s
    return hp_ext(s) if scope == "full" else s


def own_idx(cols: list) -> list:
    names = (set(data.OWN_FEATURES) - {"rv"}) | {"rv_pit"}
    idx = [i for i, c in enumerate(cols) if c in names]
    assert len(idx) == 23 == len(names), f"собственных признаков {len(idx)}, ожидалось 23"
    return idx


def key_of(step: str, scope: str) -> str:
    return eng.spec_sha({**spec_of(step, scope), "_c5": step, "_scope": scope}, STEP[step][2], SEEDS)


def ids(scope: str) -> list:
    sfx = ".full" if scope == "full" else ""
    out = []
    for st, (a, b, h, sc) in STEP.items():
        if scope in sc:
            out += [(a + sfx, st, h)] + ([(b + sfx, st, h)] if b else [])
    return out


def sha_file(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _check_steps(scope: str, steps: tuple) -> None:
    """Отказ до любой записи: неизвестная ступень; для full — ступень, не принятая на dev (`report.accepted`; RG4f — не гипотеза, без R2)."""
    bad = [s for s in steps if s not in STEP]
    if bad:
        raise SystemExit(f"неизвестные ступени {bad}; допустимы {list(STEP)} — ничего не записано")
    if scope != "full":
        return
    from models_v2.gl3v.t3c5 import report  # отложенный импорт: report импортирует fit
    try:
        acc = report.accepted()
    except Exception as e:  # решение dev не читается — принятие не доказано
        raise SystemExit(f"full: принятые на dev ступени не определены ({type(e).__name__}) — ничего не записано")
    no = [s for s in steps if s != "RG4f" and not acc.get(s)]
    if no:
        raise SystemExit(f"full: ступени {no} не приняты на dev — ничего не записано")


def register(scope: str, steps: tuple) -> None:
    """Регистрация до расчёта (повтор — не ошибка); для full — только перечисленные ступени."""
    _check_steps(scope, steps)
    have = {(r["id"], r["h"]) for r in reestr.read() if r["kind"] == "reg"}
    todo = [("T3c5.CARD", sha_file(CARD), "карточка цикла 5 (LightGBM); не конфигурация", 22)] if scope == "dev" else []
    todo += [(i, key_of(st, scope) + ("av" if i.replace(".full", "").endswith(("av", "F2f")) else ""), f"{st} {scope}", h) for i, st, h in ids(scope) if st in steps]
    for i, key, note, h in todo:
        if (i, str(h)) not in have:
            reestr.register(i, "T3", "5", scope if i != "T3c5.CARD" else "dev", CODE, key, note, h=h)


def registered(cfg: str, h: int, key: str) -> None:
    r = [x for x in reestr.read() if x["kind"] == "reg" and x["id"] == cfg and x["h"] == str(h)]
    if not r or r[0]["params_sha"] != key or r[0]["code_sha"] != CODE:
        raise SystemExit(f"{cfg}: не зарегистрирован, ключ или код не совпал — расчёт не начат")


def forecast(step: str, seed: int, scope: str, years=None):
    """(прогноз, метаданные шагов, имена признаков). years — только для проверки на малом (по умолчанию все шаги scope)."""
    spec, h = spec_of(step, scope), STEP[step][2]
    years = years or wf.STEPS[scope]
    if step == "U5":
        pr, X, y, cols = eng.matrix(5, spec["feat"], scope)
        idx = own_idx(cols)
        parts = [eng.fit_one(pr, X[:, idx], y, Y, spec, 5, seed) for Y in years]
        return pd.concat([q["test"] for q in parts], ignore_index=True), [q["meta"] for q in parts], [cols[i] for i in idx]
    pr, X, y, off, valid, cols = c2core.matrix2(h, spec["feat"], "ln", scope)
    if step == "LT22":
        parts = [f3.fit_noes(pr, X, y, Y, spec, seed) for Y in years]
        return pd.concat([q["test"] for q in parts], ignore_index=True), [q["meta"] for q in parts], list(cols)
    parts = [c2core.fit_one(pr, X, y, off, valid, Y, spec, h, seed) for Y in years]
    fc = post.apply_k("K1p", pd.concat([q["test"] for q in parts], ignore_index=True), pd.concat([q["es"] for q in parts], ignore_index=True))
    return fc, [q["meta"] for q in parts], list(cols)


def run_series(step: str, seed: int, scope: str) -> None:
    cfg, h = STEP[step][0] + (".full" if scope == "full" else ""), STEP[step][2]
    pq, js = OUT / f"{cfg}.h{h}.s{seed}.parquet", OUT / f"{cfg}.h{h}.s{seed}.json"
    keys.refuse_overwrite(pq, js)
    registered(cfg, h, key_of(step, scope))
    fc, steps, cols = forecast(step, seed, scope)
    meta = {"cfg": cfg, "h": h, "seed": seed, "step": step, "spec": spec_of(step, scope), "scope": scope, "lightgbm": lgb.__version__, "n_features": len(cols),
            "features": cols if step == "U5" else None, "code_sha": CODE, "data_sha": keys.data_sha(), "steps": steps}
    fc.to_parquet(pq)
    js.write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=float))


def geo_avg(step: str, scope: str) -> None:
    a, b, h, _ = STEP[step]
    sfx = ".full" if scope == "full" else ""
    registered(b + sfx, h, key_of(step, scope) + "av")
    p = OUT / f"{b + sfx}.h{h}.s0.parquet"
    keys.refuse_overwrite(p)
    c2final.geo([pd.read_parquet(OUT / f"{a + sfx}.h{h}.s{s}.parquet") for s in SEEDS]).to_parquet(p)
    assert np.isfinite(pd.read_parquet(p)["f"]).all()
