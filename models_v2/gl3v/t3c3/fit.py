"""T3, цикл 3, h = 22: ступень NOES (LightGBM без ранней остановки, n = n_json) и базовый ряд итога цикла 2 на full.

Расчёт и регистрация (карточка `docs/otchety/gl3v/T3/C3/C3_CARD.md`). Закрытые `t3/*` не меняются, импортируются только для чтения.
NOES: одна модель на шаг, n = n_json деревьев, без eval_set; fit — тот же, что у T3c2.M1 (`eng.make_split`, P, esy 1). Блок Y−1 не участвует.
BASE (только full): спецификация T3c2.M1 (ES), считается `c2core.fit_one` — тем же кодом, что цикл 2.
"""
from __future__ import annotations
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr, wf
from models_v2.gl3v.t3 import c2core, c2final, core, eng, keys

H, SEEDS = 22, (42, 43, 44)
ROOT, OUT = core.ROOT, core.OUT
DOC = ROOT / "docs/otchety/gl3v/T3/C3"
CARD = DOC / "C3_CARD.md"
CHAIN = ROOT / "docs/otchety/gl3v/T3/C2/chain_h22.json"
CLOSED = sorted(Path(eng.__file__).parent.glob("*.py"))  # закрытый пакет t3/*
IDS = {"dev": ("T3c3.NOES", "T3c3.F3"), "full": ("T3c3.NOES.full", "T3c3.F3.full", "T3c3.F2base.full", "T3c3.F2av.full")}
CODE = eng.code_sha(__file__, eng.__file__, core.__file__, c2core.__file__, c2final.__file__)
# sha кода при регистрации (13:56): строгое `num_trees == n_json` в fit_noes упало на шаге с насыщением (до записи любого ряда); ослаблено до `1 ≤ n_trees ≤ n_json`
# (`C3_CARD_ADD1.md`, ↺ 1). Расчёт и ключи не менялись; строки реестра остаются действующими.
CODE_REG = ("44b9a6f3afac6db011af811174da63a6f6439ffde4d5763d92bcb911b048d284", CODE)


def base_spec() -> dict:
    """Спецификация итога цикла 2 на h = 22 (цепочка M1; ветка gbdt)."""
    ch = json.loads(CHAIN.read_text())
    assert ch["branch"] == "gbdt" and ch["kind"] is None and ch["spec"]["feat"] == "mix_med" and not ch["spec"]["ntrees"]
    return ch["spec"]


def noes_spec() -> dict:
    return {**base_spec(), "ntrees": [int(core.load_params(H)["n_estimators"])]}


def closed_sha() -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in CLOSED}


def key_of(kind: str, scope: str) -> str:
    spec = noes_spec() if kind in ("NOES", "F3") else base_spec()
    return eng.spec_sha({**spec, "_k": None, "_c3": kind, "_scope": scope}, H, SEEDS)


def register(scope: str) -> None:
    """Регистрация до расчёта: dev — карточка, NOES, F3; full — NOES.full, F3.full, F2base.full, F2av.full (только после accept на dev)."""
    have = {(r["id"], r["h"]) for r in reestr.read() if r["kind"] == "reg"}
    todo = []
    if scope == "dev":
        todo.append(("T3c3.CARD", hashlib.sha256(CARD.read_bytes()).hexdigest(), "карточка цикла 3 h = 22; не конфигурация (+1 к N)"))
        todo += [("T3c3.NOES", key_of("NOES", "dev"), "NOES: gbdt, n = n_json, без ранней остановки; dev, 3 зерна"),
                 ("T3c3.F3", key_of("F3", "dev"), "F3: геометрическое среднее зёрен NOES, dev")]
    else:
        todo += [("T3c3.NOES.full", key_of("NOES", "full"), "NOES full 2017–2026, 3 зерна (после accept на dev)"),
                 ("T3c3.F3.full", key_of("F3", "full"),"F3 full: среднее зёрен NOES.full"),
                 ("T3c3.F2base.full", key_of("F2base", "full"), "база: T3c2.M1 (ES) на full, 3 зерна — для сравнения, не выбор"),
                 ("T3c3.F2av.full", key_of("F2base", "full") + "av", "база: геометрическое среднее зёрен F2base.full")]
    for i, key, note in todo:
        if (i, str(H)) not in have:
            reestr.register(i, "T3", "3", scope if i != "T3c3.CARD" else "dev", CODE, key, note, h=H)


def fit_noes(pr, X, y, Y, spec, seed) -> dict:
    fit, es, test, _ = eng.make_split(pr, Y, spec)
    (n,) = spec["ntrees"]
    t0, c0 = time.time(), time.process_time()
    m = lgb.LGBMRegressor(**eng._params(spec, H, seed, Y, n)).fit(X[fit], y[fit])  # без eval_set и callbacks: остановки нет
    # LightGBM сам прекращает рост, когда ни одно разбиение не проходит min_split_gain (насыщение) — это не остановка по валидации
    assert 1 <= m.booster_.num_trees() <= n, "число деревьев вне [1, n_json]"
    te = pr.loc[test, ["date", "ticker"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=eng._pred(m, X, test))
    meta = {"year": Y, "n_fit": len(fit), "n_es_unused": len(es), "n_test": len(test), "n_trees": int(m.booster_.num_trees()), "n_max": int(n),
            "max_tp_fit": str(pr.loc[fit, "tp"].max().date()), "cpu_s": time.process_time() - c0, "wall_s": time.time() - t0}
    return {"test": te, "meta": meta}


def run_series(cfg: str, kind: str, scope: str, seed: int) -> None:
    """Один ряд (зерно): `T3c3.<cfg>.h22.s<seed>.parquet` + json; готовый ряд не перезаписывается; регистрация обязана быть."""
    pq, js = OUT / f"{cfg}.h{H}.s{seed}.parquet", OUT / f"{cfg}.h{H}.s{seed}.json"
    keys.refuse_overwrite(pq, js)
    reg = [r for r in reestr.read() if r["kind"] == "reg" and r["id"] == cfg and r["h"] == str(H)]
    if not reg or reg[0]["params_sha"] != key_of(kind, scope) or reg[0]["code_sha"] not in CODE_REG:
        raise SystemExit(f"{cfg}: не зарегистрирован или ключ/код не совпал — расчёт не начат")
    spec = noes_spec() if kind == "NOES" else base_spec()
    pr, X, y, off, valid, cols = c2core.matrix2(H, spec["feat"], "ln", scope)
    years = wf.STEPS[scope]
    if kind == "NOES":
        parts = [fit_noes(pr, X, y, Y, spec, seed) for Y in years]
    else:
        parts = [c2core.fit_one(pr, X, y, off, valid, Y, spec, H, seed) for Y in years]
    fc = pd.concat([q["test"] for q in parts], ignore_index=True)
    meta = {"cfg": cfg, "h": H, "seed": seed, "kind": kind, "spec": spec, "scope": scope, "lightgbm": lgb.__version__, "n_features": len(cols),
            "code_sha": CODE, "data_sha": keys.data_sha(), "closed_sha": closed_sha(), "steps": [q["meta"] for q in parts],
            "cpu_s_total": float(sum(q["meta"]["cpu_s"] for q in parts))}
    fc.to_parquet(pq)
    js.write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=float))


def finish(scope: str) -> None:
    """Среднее зёрен (AV, как цикл 2) и строки res: D1 по общим ключам (как в реестре цикла 2)."""
    from models_v2.gl3v.common import evalq
    pairs = [("T3c3.NOES", "T3c3.F3")] if scope == "dev" else [("T3c3.NOES.full", "T3c3.F3.full"), ("T3c3.F2base.full", "T3c3.F2av.full")]
    yrs = range(2017, 2022) if scope == "dev" else range(2017, 2026)
    for seeds_id, av_id in pairs:
        fr = {s: pd.read_parquet(OUT / f"{seeds_id}.h{H}.s{s}.parquet") for s in SEEDS}
        p = OUT / f"{av_id}.h{H}.s0.parquet"
        if not p.exists():
            keys.refuse_overwrite(p)
            c2final.geo(list(fr.values())).to_parquet(p)
        L = evalq.align({f"s{s}": f for s, f in fr.items()})
        d1 = float(evalq.d1(L, list(L.columns[4:]), years=yrs).mean())
        for i, v in ((seeds_id, d1), (av_id, float(evalq.d1(evalq.align({"x": pd.read_parquet(p)}), ["x"], years=yrs)["x"]))):
            if not any(r["kind"] == "res" and r["id"] == i and r["h"] == str(H) for r in reestr.read()):
                reestr.record(i, v, h=H)
