"""T2S5 / T3S4: цепочка ступеней — лестницы независимо от базы до первого не прошедшего (50); сочетание K_m; S1 последним; решения (42); сложность (43).

Решение — против базы решений (спецификация действующей рекомендованной, три зерна, КЛ базы); запись один раз в файл решений случая; регистрация — до расчёта и до решения.
K_m: вершины принятых измерений вместе; при отказе — без измерения с наибольшей одиночной потерей (при равенстве — по порядку измерений), до m = 2.
S1 — одно зерно 42 поверх вершины (принятое сочетание, иначе простейшая принятая по (43), иначе база). Лестницы независимы: следующая ступень каждой — «к счёту» одновременно.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t2s5.case import Case, DEV_YEARS


def load(C: Case) -> list:
    return reg.load_decisions(C.decisions)


def dec(C: Case) -> dict:
    return {r["id"]: r for r in load(C)}


def tips(C: Case, d: dict | None = None) -> dict:
    """Измерение → вершина (последняя принятая ступень лестницы); измерения без принятых не входят."""
    d = dec(C) if d is None else d
    t = {}
    for dim in C.dims:
        ok = [k for k in C.ladder(dim) if k in d and d[k]["accepted"]]
        if ok:
            t[dim] = ok[-1]
    return t


def stopped(C: Case, k: str, d: dict) -> bool:
    """Ступень k не считается, если предыдущая в её лестнице не принята (после отказа — «после остановки»)."""
    lad = C.ladder(C.cand[k][0])
    return any(p in d and not d[p]["accepted"] for p in lad[:lad.index(k)])


def resolved(C: Case, d: dict) -> bool:
    return all(k in d or stopped(C, k, d) for k in C.cand)


def next_combo(C: Case, d: dict) -> dict | None:
    """Следующее сочетание {id, tips} или None (ступени не кончены, сочетание принято, m < 2)."""
    if not resolved(C, d):
        return None
    t = tips(C, d)
    while len(t) >= 2:
        kid = f"K{len(t)}"
        if kid not in d:
            return {"id": kid, "tips": dict(t)}
        if d[kid]["accepted"]:
            return None
        worst = max(t, key=lambda x: (d[t[x]]["ni"]["loss_pct"], -C.dims.index(x)))
        t.pop(worst)
    return None


def accepted_combo(d: dict) -> str | None:
    ok = [k for k in d if k.startswith("K") and d[k]["accepted"]]
    return ok[0] if ok else None


def combo_done(C: Case, d: dict) -> bool:
    return resolved(C, d) and next_combo(C, d) is None


def vertex(C: Case, d: dict) -> str | None:
    """Вершина принятых для S1: принятое сочетание; иначе простейшая принятая одиночная ступень по (43) (только модели dev); иначе None (база)."""
    c = accepted_combo(d)
    if c:
        return c
    ok = [k for k in C.cand if k in d and d[k]["accepted"]]
    return min(ok, key=lambda k: simple_key(complexity(C, k, ("dev",)))) if ok else None


def cfg_of(C: Case, k: str):
    d = dec(C)
    if k in C.cand:
        return C.cfg_of(k)
    if k == "S1":
        v = vertex(C, d)
        return C.seed_cfg(C.base_cfg if v is None else cfg_of(C, v))
    if k in d:
        return type(C.base_cfg)(**{**d[k]["cfg"], "seeds": tuple(d[k]["cfg"]["seeds"])})
    nc = next_combo(C, d)
    if nc and nc["id"] == k:
        return C.combo_cfg(nc["tips"])
    raise SystemExit(f"{k}: нет такой ступени")


def status(C: Case) -> list:
    """Строки по порядку: id, состояние (принята | не принята | к счёту | ждёт решения предыдущего | после остановки | не требуется), решение."""
    d, out = dec(C), []
    for k in C.cand:
        if k in d:
            out.append({"id": k, "status": "принята" if d[k]["accepted"] else "не принята", "decision": d[k]})
        elif stopped(C, k, d):
            out.append({"id": k, "status": "после остановки не считался"})
        else:
            lad = C.ladder(C.cand[k][0])
            out.append({"id": k, "status": "к счёту" if all(p in d for p in lad[:lad.index(k)]) else "ждёт решения предыдущего"})
    for k in sorted((x for x in d if x.startswith("K")), reverse=True):
        out.append({"id": k, "status": "принята" if d[k]["accepted"] else "не принята", "decision": d[k]})
    nc = next_combo(C, d)
    if nc:
        out.append({"id": nc["id"], "status": "к счёту"})
    elif resolved(C, d) and not any(x.startswith("K") for x in d) and len(tips(C, d)) < 2:
        out.append({"id": "K", "status": "не требуется (принятых измерений меньше двух)"})
    if "S1" in d:
        out.append({"id": "S1", "status": "принята" if d["S1"]["accepted"] else "не принята", "decision": d["S1"]})
    elif combo_done(C, d) and vertex(C, d) is None:
        out.append({"id": "S1", "status": "не требуется (принятых ступеней нет: S1 повторил бы завершённую S1 действующей рекомендованной)"})
    else:
        out.append({"id": "S1", "status": "к счёту" if combo_done(C, d) else "ждёт решения предыдущего"})
    return out


def next_ids(C: Case) -> list:
    return [r["id"] for r in status(C) if r["status"] == "к счёту"]


def _frames(C: Case, pairs: list) -> list:
    return sel.raw_frames(pairs, C.h)


def base_raw(C: Case, window: str = "dev") -> list:
    add = C.base_add if (C.base_add and window == "full") else (None,) * len(C.base_dev)
    return _frames(C, [[a] + ([b] if b else []) for a, b in zip(C.base_dev, add)])


def base_fin(C: Case, window: str = "dev") -> list:
    return sel.final_frames(base_raw(C, window), C.base_kl, C.base_label, C.h)


def raw_of(C: Case, k: str, window: str = "dev") -> list:
    """Кадры ряда ступени: dev — шаги 2017–2021; full — плюс добавка 2022–2025 (только у принятых)."""
    seeds = cfg_of(C, k).seeds
    return _frames(C, [[a] + ([b] if window == "full" else []) for a, b in zip(C.files(k, "dev", seeds), C.files(k, "add", seeds))])


def fin_of(C: Case, k: str, window: str = "dev") -> list:
    return sel.final_frames(raw_of(C, k, window), dec(C)[k]["pick"], C.rid(k), C.h)


def dev_part(frames: list) -> list:
    """Шаги 2017–2021 (ряд базы h5/h22 содержит и 2022–2025; решение (42) — только dev)."""
    return [d[d["date"].dt.year <= DEV_YEARS[-1]] for d in frames]


def last_accepted(C: Case) -> str | None:
    ok = [r["id"] for r in load(C) if r["accepted"]]
    return ok[-1] if ok else None


def need_ids(C: Case, k: str) -> list:
    return [C.rid(k)] + [f"{C.rid(k)}.{v}" for v in sel.VARIANTS]


def decide(C: Case, k: str) -> dict:
    """Решение (42) для ступени k: только в состоянии «к счёту», при регистрации всех пар и готовом ряде dev; запись один раз."""
    row = next((r for r in status(C) if r["id"] == k), None)
    if row is None or row["status"] != "к счёту":
        raise SystemExit(f"{k}: решение недопустимо (состояние: {row['status'] if row else 'нет такой'}) — ничего не записано")
    cfg, d0 = cfg_of(C, k), dec(C)
    miss = [i for i in need_ids(C, k) if i not in reg.have(C.h)]
    if miss or not all(p.exists() for p in C.files(k, "dev", cfg.seeds)):
        raise SystemExit(f"{k}: не зарегистрировано {miss} или нет ряда — ничего не записано")
    prev, raw = last_accepted(C), sel.raw_frames([[p] for p in C.files(k, "dev", cfg.seeds)], C.h)
    if len(raw) != len(cfg.seeds):
        raise SystemExit(f"{k}: кадров {len(raw)}, зёрен {len(cfg.seeds)} — решение по спецификации идёт по всем зёрнам (№ 221 а)")
    d = {"id": k, "cfg": asdict(cfg), "prev": prev, "tips": (next_combo(C, d0) or {}).get("tips") if k.startswith("K") else None}
    bf = dev_part(base_fin(C))
    d |= sel.evaluate(raw, C.rid(k), bf, dev_part(fin_of(C, prev)) if prev else None, C.h)
    cand = sel.final_frames(raw, d["pick"], C.rid(k), C.h)
    d["kl0"] = sel.ni(sel.final_frames(raw, "KL0", C.rid(k), C.h), bf, C.h) if d["pick"] != "KL0" else None
    d["vs_rec"] = sel.ni(cand, bf[:C.rec_seeds_n], C.h)  # справочно: против действующей рекомендованной (её зёрна)
    d["series_sha"] = reg.sha_files(C.files(k, "dev", cfg.seeds))
    reg.save_decision(C.decisions, d)
    return d


def models(C: Case, k: str, stages: tuple = ("dev", "add")) -> list:
    """Модели ряда без повторов: по одной записи на (зерно, год-якорь). База — контрольный расчёт за все годы."""
    if k == "B":
        ms = json.loads(C.control_path().read_text())["models"]
    elif k == "REC":  # действующая рекомендованная: сведения о её моделях из мета её рядов
        ms = [dict(m, seed=m.get("seed", d.get("seed", 42))) for d in map(lambda p: json.loads(Path(p).read_text()), C.rec_meta) for m in d["models"]]
    else:
        cfg, ms = cfg_of(C, k), []
        for st in stages:
            for s in cfg.seeds:
                p = C.meta_path(k, st, s)
                if p.exists():
                    ms += [dict(m, seed=s) for m in json.loads(p.read_text())["models"]]
    seen, out = set(), []
    for m in ms:
        key = (m["seed"], m.get("anchor", m.get("model_year")))
        if key not in seen:
            seen.add(key)
            out.append(m)
    return out


def complexity(C: Case, k: str, stages: tuple = ("dev", "add")) -> dict:
    """(43): листья всех деревьев модели, входы, число моделей на зерно, деревья, зёрна, время обучения и прогноза."""
    md = models(C, k, stages)
    cfg = {"B": C.base_cfg, "REC": C.rec_cfg}.get(k) or cfg_of(C, k)
    lv, tr = [m["leaves"] for m in md], [m.get("trees", m.get("n_trees")) for m in md]
    nseed, pred = len({m["seed"] for m in md}), [m["pred_sec_sber"] for m in md if "pred_sec_sber" in m]
    return {"leaves_model": float(np.mean(lv)), "leaves_min": min(lv), "leaves_max": max(lv), "features": C.n_inputs(cfg), "n_models": len(md) // max(nseed, 1), "seeds": len(cfg.seeds),
            "trees_mean": float(np.mean(tr)), "trees_min": min(tr), "trees_max": max(tr), "fit_sec": float(np.median([m["fit_sec"] for m in md])),
            "pred_sec": float(np.median(pred)) if pred else None}


def simple_key(c: dict) -> tuple:
    """(43): листья всех деревьев версии = листьев на модель × число зёрен; затем входы, затем число моделей."""
    return (round(c["leaves_model"] * c["seeds"]), c["features"], c["n_models"])


def recommended(C: Case, cx: dict) -> str:
    """Простейшая по (43) среди принятых и действующей рекомендованной («REC»); при равенстве остаётся действующая. База решений («B») — только справка."""
    ok = [r["id"] for r in status(C) if r["status"] == "принята"]
    return min(["REC"] + ok, key=lambda k: (simple_key(cx[k]), k != "REC")) if ok else "REC"
