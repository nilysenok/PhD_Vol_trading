"""T3C10: порядок TR → S1 → S2 → S3 (50); решения: TR — R2 против `T3c2.RG4` (K1p), S — (42) против точной версии (92); решение пишется один раз в `C10_DECISIONS.json`.

Точная версия для (42): TR с выбранной на её ряде калибровкой, если TR принята; иначе `T3c2.RG4` (K1p в ряду, = F2f на dev). S-ступени сравниваются с ней, а не друг с другом
(малые потери не накапливаются); S(k) считается поверх принятых предыдущих S. Первая не прошедшая S останавливает цепочку (50); последняя принятая — справочное сравнение.
Регистрация обязана быть раньше расчёта и раньше решения. Выбор — только dev; full — оценка принятых (70).
"""
from __future__ import annotations

import json

import numpy as np

from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t3c10 import cal, spec as S

BASE_FILES = [S.OUT / f"{S.BASE_ID}.h{S.H}.s{s}.parquet" for s in S.SEEDS]
BASE_FULL_FILES = [S.OUT / f"T3c5.RG4f.full.h{S.H}.s{s}.parquet" for s in S.SEEDS]


def load() -> list:
    return reg.load_decisions(S.DECISIONS)


def _dec() -> dict:
    return {r["id"]: r for r in load()}


def load_pick(k: str) -> str:
    return _dec()[k]["pick"]


def accepted_ids() -> set:
    return {k for k, r in _dec().items() if r["accepted"]}


def status() -> list:
    """Строки по порядку: id, состояние (принята | не принята | к счёту | ждёт решения предыдущего | после остановки (50)), решение."""
    d, out = _dec(), []
    for k in S.ORDER:
        if k in d:
            out.append({"id": k, "status": "принята" if d[k]["accepted"] else "не принята", "decision": d[k]})
            continue
        i = S.ORDER.index(k)
        prev = S.ORDER[:i]
        if any(x not in d for x in prev):
            st = "ждёт решения предыдущего"
        elif i >= 2 and not d[prev[-1]]["accepted"]:
            st = "после остановки (50)"
        else:
            st = "к счёту"
        out.append({"id": k, "status": st})
    return out


def next_ids() -> list:
    return [r["id"] for r in status() if r["status"] == "к счёту"][:1]


def cfg_of(k: str) -> S.Cfg:
    return S.cfg_of(k, accepted_ids())


def base_raw() -> list:
    return sel.raw_frames([[f] for f in BASE_FILES], S.H)


def raw_of(k: str, scope: str = "dev") -> tuple:
    return cal.read(S.files(k, scope, cfg_of(k).seeds), S.es_files(k, scope, cfg_of(k).seeds))


def fin_of(k: str, scope: str = "dev") -> list:
    raw, es = raw_of(k, scope)
    return cal.final_frames(raw, es, _dec()[k]["pick"], S.label(k))


def exact_fin() -> list:
    """Точная версия dev (92): TR + её калибровка, если TR принята; иначе `T3c2.RG4` (K1p в ряду)."""
    return fin_of("TR") if "TR" in accepted_ids() else [d[cal.KEYS] for d in base_raw()]


def last_accepted_s() -> str | None:
    ok = [r["id"] for r in status() if r["status"] == "принята" and r["id"] != "TR"]
    return ok[-1] if ok else None


def decide(k: str) -> dict:
    """Решение ступени k: состояние «к счёту», регистрация пар и готовый ряд dev; запись один раз."""
    row = next((r for r in status() if r["id"] == k), None)
    if row is None or row["status"] != "к счёту":
        raise SystemExit(f"{k}: решение недопустимо (состояние: {row['status'] if row else 'нет такой'}) — ничего не записано")
    cfg = cfg_of(k)
    need = [S.label(k)] + [f"{S.label(k)}.{v}" for v in S.CALS]
    miss = [i for i in need if i not in reg.have(S.H)]
    if miss or not all(p.exists() for p in S.files(k, "dev", cfg.seeds) + S.es_files(k, "dev", cfg.seeds)):
        raise SystemExit(f"{k}: не зарегистрировано {miss} или нет ряда — ничего не записано")
    raw, es = raw_of(k)
    rows, pick = cal.rows_dev(raw, es, S.label(k))
    cand = cal.final_frames(raw, es, pick, S.label(k))
    d = {"id": k, "cfg": cfg.__dict__, "pick": pick, "cal_rows": rows, "dev": sel.m17_pair(raw, cand, S.H, "dev")}
    if k == "TR":
        m, ok = cal.r2(base_raw(), cand)
        d |= {"r2": m, "accepted": ok}
    else:
        prev = last_accepted_s()
        r = sel.ni(cand, exact_fin(), S.H)
        d |= {"ni": r, "steady": sel.steadiness(cand, exact_fin(), S.H), "accepted": bool(r["accepted"]), "prev": prev}
        if prev:
            d["ni_prev"] = sel.ni(cand, fin_of(prev), S.H)
    d["series_sha"] = reg.sha_files(S.files(k, "dev", cfg.seeds))
    reg.save_decision(S.DECISIONS, d)
    return d


def models(k: str, scope: str = "dev") -> list:
    """Сведения о моделях ряда: по записи на (зерно, шаг)."""
    return [dict(m, seed=s) for s in cfg_of(k).seeds if S.meta_path(k, scope, s).exists() for m in json.loads(S.meta_path(k, scope, s).read_text())["steps"]]


def complexity(k: str) -> dict:
    """(43): число деревьев и листьев модели шага 2021 (зерно 42), среднее по шагам, входы, зёрна, время обучения. Для TR/ES-модели деревьев — финальной."""
    md, cfg = models(k), cfg_of(k)
    m21 = [m for m in md if m["year"] == 2021 and m["seed"] == 42][0]
    return {"leaves_2021": m21["leaves"], "trees_2021": m21["n_trees"], "leaves_mean": float(np.mean([m["leaves"] for m in md])), "trees_mean": float(np.mean([m["n_trees"] for m in md])),
            "features": cfg.feats, "seeds": len(cfg.seeds), "n_models": len(md), "fit_sec": float(np.median([m["fit_sec"] for m in md])), "n_fit_2021": m21.get("n_ref", m21["n_fit"])}
