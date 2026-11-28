"""Р5-SIMPLGB: таблица сложности (43), (88): признаки, деревья по шагам (мета рядов), точное число листьев модели шага 2021 (переобучение при
измерении, зерно 42), время одного обучения и время прогноза одной бумаги (SBER, 2021) при фиксированном числе потоков (`n_jobs = 1`).

python3 -W ignore -m models_v2.gl3v.t3s2.measure --write | --check   (--check не измеряет время: сверяет детерминированные поля со снимком)
"""
from __future__ import annotations

import json
import statistics
import sys
import time

import numpy as np

from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3s2 import chain, fit as F, spec as S

SNAP = S.DOC / "S2_COMPLEXITY.json"
STEP, SEED, N_JOBS = 2021, 42, 1
TRAIN_REP, PRED_REP, TICKER = 3, 20, "SBER"


def versions() -> list:
    """(id, состояние) L4 и всех кандидатов с собственным рядом, по порядку цепочки."""
    return [(S.BASE_ID, S.state_dict())] + [(r["id"], r["state"]) for r in chain.status() if r["dim"] != "cal" and "decision" in r]


def metas(k: str) -> list:
    """Мета шагов рядов k (dev и, если есть, full-добавка) по зёрнам и годам ≤ 2025."""
    out = []
    for st in ("dev",) if k == S.BASE_ID else ("dev", "full"):
        for p in S.paths(k, st):
            if p.with_suffix(".json").exists():
                out += [s for s in json.loads(p.with_suffix(".json").read_text())["steps"] if s["year"] <= 2025]
    return out


def deterministic(k: str, state: dict) -> dict:
    spec, names, R = S.spec_of(state)
    t = [m["n_trees"] for m in metas(k) if m.get("model_year", m["year"]) == m["year"]]
    return {"id": k, "features": 23 if names is None else len(names), "retrain": R, "trainings_9y": -(-9 // R), "trees_mean": round(float(np.mean(t)), 2), "trees_min": int(min(t)),
            "trees_max": int(max(t)), "n_models": len(t), "leaves_cap": sorted({int(e["num_leaves"]) for e in spec["hp_by_year"].values()})}


def timed(state: dict) -> dict:
    """Переобучение шага 2021 (зерно 42): точные листья и время обучения; время прогноза одной бумаги."""
    spec, names, _ = S.spec_of(state)
    pr, X, y, cols = eng.matrix(S.H, spec["feat"], "full")
    Xs = X[:, F.columns(cols, names)]
    tr = []
    for _ in range(TRAIN_REP):
        t0 = time.perf_counter()
        m, _n = F.fit_model(pr, Xs, y, STEP, spec, SEED)
        tr.append(time.perf_counter() - t0)
    df = m.booster_.trees_to_dataframe()
    ix = pr.index[(pr["date"].dt.year == STEP) & (pr["ticker"] == TICKER)].to_numpy()
    pt = []
    for _ in range(PRED_REP):
        t0 = time.perf_counter()
        eng._pred(m, Xs, ix)
        pt.append(time.perf_counter() - t0)
    return {"trees_2021": int(m.booster_.num_trees()), "leaves_2021": int(df["split_feature"].isna().sum()), "train_s": round(statistics.median(tr), 3),
            "predict_ms": round(1000 * statistics.median(pt), 3), "predict_rows": int(len(ix)), "n_jobs": N_JOBS}


def build() -> dict:
    rows = []
    for k, st in versions():
        rows.append(deterministic(k, st) | timed(st))
    return {"step": STEP, "seed": SEED, "ticker": TICKER, "repeats": [TRAIN_REP, PRED_REP], "n_jobs": N_JOBS, "rows": rows}


def check() -> int:
    snap = json.loads(SNAP.read_text())
    det = {r["id"]: r for r in snap["rows"]}
    bad = []
    for k, st in versions():
        d = deterministic(k, st)
        old = {f: det.get(k, {}).get(f) for f in d}
        if old != d:
            bad.append(f"{k}: {old} != {d}")
    print("совпало" if not bad else "РАСХОДИТСЯ:\n" + "\n".join(bad))
    return 1 if bad else 0


def main(a: list) -> int:
    if a == ["--write"]:
        if SNAP.exists():
            raise SystemExit("S2_COMPLEXITY.json уже записан — перезапись отказана")
        SNAP.write_text(json.dumps(build(), indent=1, sort_keys=True, ensure_ascii=False))
        print("записан", SNAP.name)
        return 0
    if a == ["--check"]:
        return check()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
