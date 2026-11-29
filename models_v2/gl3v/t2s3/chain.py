"""T2S3: цепочка (карточка §0): лестницы DEPTH, GP, REFIT независимо от базы до первого не прошедшего (50); сочетание K_m; S1 последним.

Решение (42) — против базы `T2-FULL` + КЛ2 (она же рекомендованная), запись один раз в `decisions.json`; регистрация — до расчёта и до решения.
K_m: вершины принятых измерений вместе; при отказе — без измерения с наибольшей одиночной потерей (как S2); S1 — одно зерно 42 поверх вершины принятых (сочетание, иначе простейшая принятая, иначе база).
"""
from __future__ import annotations

import json

import numpy as np

from models_v2.gl3v.t2s3 import spec as S
from models_v2.gl3v.t2s4 import calc, reg, sel


def load() -> list:
    return reg.load_decisions(S.DECISIONS)


def _dec() -> dict:
    return {r["id"]: r for r in load()}


def tips(d: dict | None = None) -> dict:
    """Измерение → вершина (последняя принятая ступень лестницы); измерения без принятых не входят."""
    d = _dec() if d is None else d
    t = {}
    for dim in S.DIMS:
        ok = [k for k in S.ladder(dim) if k in d and d[k]["accepted"]]
        if ok:
            t[dim] = ok[-1]
    return t


def _stopped(k: str, d: dict) -> bool:
    """Ступень k не считается, если предыдущая в её лестнице не принята (после отказа — «после остановки»)."""
    lad = S.ladder(S.CAND[k][0])
    return any(p in d and not d[p]["accepted"] for p in lad[:lad.index(k)])


def ladders_resolved(d: dict) -> bool:
    return all(k in d or _stopped(k, d) for k in S.CAND)


def next_combo(d: dict) -> dict | None:
    """Следующее сочетание {id, tips} или None (ступени не кончены, сочетание принято, m < 2)."""
    if not ladders_resolved(d):
        return None
    t = tips(d)
    while len(t) >= 2:
        kid = f"K{len(t)}"
        if kid not in d:
            return {"id": kid, "tips": dict(t)}
        if d[kid]["accepted"]:
            return None
        worst = max(t, key=lambda x: (d[t[x]]["ni"]["loss_pct"], -S.DIMS.index(x)))
        t.pop(worst)
    return None


def accepted_combo(d: dict) -> str | None:
    ok = [k for k in d if k.startswith("K") and d[k]["accepted"]]
    return ok[0] if ok else None


def combo_done(d: dict) -> bool:
    """Этап сочетаний завершён: ступени решены и новых сочетаний не требуется."""
    return ladders_resolved(d) and next_combo(d) is None


def vertex(d: dict, cx: dict | None = None) -> str | None:
    """Вершина принятых для S1: принятое сочетание; иначе простейшая принятая одиночная ступень по (43); иначе None (база)."""
    c = accepted_combo(d)
    if c:
        return c
    ok = [k for k in S.CAND if k in d and d[k]["accepted"]]
    if not ok:
        return None
    cx = cx or {k: complexity(k, ("dev",)) for k in ok}  # только модели шагов dev: вершина не меняется от появления добавки full
    return min(ok, key=lambda k: simple_key(cx[k]))


def cfg_of(k: str) -> calc.Cfg:
    d = _dec()
    if k in S.CAND:
        return S.cfg_of(k)
    if k == "S1":
        v = vertex(d)
        return S.seed_cfg(S.BASE_CFG if v is None else cfg_of(v))
    if k in d:
        return calc.Cfg(**{**d[k]["cfg"], "seeds": tuple(d[k]["cfg"]["seeds"])})
    nc = next_combo(d)
    if nc and nc["id"] == k:
        return S.combo_cfg(nc["tips"])
    raise SystemExit(f"{k}: нет такой ступени")


def status() -> list:
    """Строки по порядку: id, состояние (принята | не принята | к счёту | ждёт | после остановки | не требуется), решение."""
    d, out, due = _dec(), [], False
    for k in S.CAND:
        if k in d:
            out.append({"id": k, "status": "принята" if d[k]["accepted"] else "не принята", "decision": d[k]})
        elif _stopped(k, d):
            out.append({"id": k, "status": "после остановки не считался"})
        else:
            lad = S.ladder(S.CAND[k][0])
            first = not due and all(p in d for p in lad[:lad.index(k)])
            out.append({"id": k, "status": "к счёту" if first else "ждёт решения предыдущего"})
            due = due or first
    for k in sorted(x for x in d if x.startswith("K") and x not in S.CAND):
        out.append({"id": k, "status": "принята" if d[k]["accepted"] else "не принята", "decision": d[k]})
    nc = next_combo(d)
    if nc:
        out.append({"id": nc["id"], "status": "к счёту"})
    elif ladders_resolved(d) and not any(x.startswith("K") for x in d) and len(tips(d)) < 2:
        out.append({"id": "K", "status": "не требуется (принятых измерений меньше двух)"})
    if "S1" in d:
        out.append({"id": "S1", "status": "принята" if d["S1"]["accepted"] else "не принята", "decision": d["S1"]})
    else:
        out.append({"id": "S1", "status": "к счёту" if combo_done(d) and not due else "ждёт решения предыдущего"})
    return out


def next_ids() -> list:
    return [r["id"] for r in status() if r["status"] == "к счёту"][:1]


def stage_files(k: str, stage: str) -> list:
    return [[p] for p in S.files(k, stage, cfg_of(k).seeds)]


def base_raw() -> list:
    return sel.raw_frames([[p] for p in S.BASE_FILES], S.H)


def base_fin() -> list:
    return sel.final_frames(base_raw(), S.BASE_KL, S.BASE_LABEL, S.H)


def raw_of(k: str, window: str = "dev") -> list:
    """Кадры ряда ступени: dev — шаги 2017–2021; full — плюс добавка 2022–2025 (только у принятых)."""
    seeds = cfg_of(k).seeds
    fs = [[a] + ([b] if window == "full" else []) for a, b in zip(S.files(k, "dev", seeds), S.files(k, "add", seeds))]
    return sel.raw_frames(fs, S.H)


def fin_of(k: str, window: str = "dev") -> list:
    return sel.final_frames(raw_of(k, window), _dec()[k]["pick"], S.label(k), S.H)


def last_accepted() -> str | None:
    ok = [r["id"] for r in status() if r["status"] == "принята"]
    return ok[-1] if ok else None


def dev_part(frames: list) -> list:
    """Шаги 2017–2021 (ряд базы содержит и 2022–2025; решение (42) — только dev, ключи совпадают с рядом кандидата)."""
    return [d[d["date"].dt.year <= S.DEV_YEARS[-1]] for d in frames]


def decide(k: str) -> dict:
    """Решение (42) для ступени k: в состоянии «к счёту», при регистрации всех пар и готовом ряде dev; запись один раз."""
    row = next((r for r in status() if r["id"] == k), None)
    if row is None or row["status"] != "к счёту":
        raise SystemExit(f"{k}: решение недопустимо (состояние: {row['status'] if row else 'нет такой'}) — ничего не записано")
    cfg = cfg_of(k)
    miss = [i for i in [f"{S.PREFIX}.{k}"] + [f"{S.PREFIX}.{k}.{v}" for v in sel.VARIANTS] if i not in reg.have(S.H)]
    if miss or not all(p.exists() for p in S.files(k, "dev", cfg.seeds)):
        raise SystemExit(f"{k}: не зарегистрировано {miss} или нет ряда — ничего не записано")
    prev, raw = last_accepted(), sel.raw_frames([[p] for p in S.files(k, "dev", cfg.seeds)], S.H)  # ключ и код проверены при расчёте (`run compute`)
    d = {"id": k, "cfg": cfg.__dict__, "prev": prev, "tips": (next_combo(_dec()) or {}).get("tips") if k.startswith("K") else None}
    bf = dev_part(base_fin())
    d |= sel.evaluate(raw, S.label(k), bf, dev_part(fin_of(prev)) if prev else None, S.H)
    d["kl0"] = sel.ni(sel.final_frames(raw, "KL0", S.label(k), S.H), bf, S.H) if d["pick"] != "KL0" else None
    d["series_sha"] = reg.sha_files(S.files(k, "dev", cfg.seeds))
    reg.save_decision(S.DECISIONS, d)
    return d


def models(k: str, stages: tuple = ("dev", "add")) -> list:
    """Сведения о моделях ряда (dev — 2017–2021, add — 2022–2025; база — контрольный расчёт за все годы)."""
    if k == "B":
        return json.loads((S.OUT / "B_control_h1.json").read_text())["models"]
    out = []
    for st in stages:
        if S.meta_path(k, st).exists():
            out += json.loads(S.meta_path(k, st).read_text())["models"]
    return out


def complexity(k: str, stages: tuple = ("dev", "add")) -> dict:
    """(43): листья на модель, входы, число моделей, деревья, время обучения и прогноза."""
    cfg = S.BASE_CFG if k == "B" else cfg_of(k)
    md = models(k, stages)
    lv, tr = [x["leaves"] for x in md], [x["trees"] for x in md]
    return {"leaves_model": float(np.mean(lv)), "leaves_min": min(lv), "leaves_max": max(lv), "features": 234, "n_models": len(md), "depth": cfg.depth, "trees_mean": float(np.mean(tr)),
            "trees_min": min(tr), "trees_max": max(tr), "fit_sec": float(np.median([x["fit_sec"] for x in md])), "pred_sec": float(np.median([x["pred_sec_sber"] for x in md])), "seeds": len(cfg.seeds)}


def recommended(cx: dict) -> str:
    """Простейшая принятая по (43): листья всех деревьев модели, затем входы, затем число моделей; иначе база."""
    ok = [r["id"] for r in status() if r["status"] == "принята"]
    return min(ok, key=lambda k: simple_key(cx[k])) if ok else "B"


def simple_key(c: dict) -> tuple:
    """(43): листья всех деревьев версии = листьев на модель × число зёрен (одно зерно — ступень упрощения вычислений, (115) а); затем входы, затем моделей."""
    return (round(c["leaves_model"] * c["seeds"]), c["features"], c["n_models"])
