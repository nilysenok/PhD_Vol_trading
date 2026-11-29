"""T2S4: цепочка ступеней, решения (42) против базы K3 + КЛ0, вершина DEPTH и рекомендованная версия (43).

Порядок: D3 → D1 (только после принятой D3, (50)) → S1 (после завершения DEPTH) → Kc (только если есть принятая вершина DEPTH и принята S1).
Решение пишется один раз в `decisions.json`; регистрация обязана быть раньше решения и раньше расчёта. Базой остаётся K3 + КЛ0 (не накапливает малые потери).
"""
from __future__ import annotations

from models_v2.gl3v.t2s4 import reg, sel, spec as S


def load() -> list:
    return reg.load_decisions(S.DECISIONS)


def tip(dec: dict | None = None) -> str | None:
    """Вершина DEPTH — последняя принятая из D3, D1; None — принятых нет."""
    d = dec if dec is not None else {r["id"]: r for r in load()}
    ok = [k for k in ("D3", "D1") if k in d and d[k]["accepted"]]
    return ok[-1] if ok else None


def status() -> list:
    """Строки по порядку: id, состояние (принята | не принята | к счёту | ждёт | после остановки | не требуется), решение."""
    d = {r["id"]: r for r in load()}
    out, wait = [], False
    for k in S.ORDER:
        if k in d:
            out.append({"id": k, "status": "принята" if d[k]["accepted"] else "не принята", "decision": d[k]})
            continue
        st = "ждёт решения предыдущего" if wait else "к счёту"
        if k == "D1" and "D3" in d and not d["D3"]["accepted"]:
            st = "после остановки не считался"
        if k == "S1" and not all(x in d or (x == "D1" and "D3" in d and not d["D3"]["accepted"]) for x in ("D3", "D1")):
            st = "ждёт решения предыдущего"
        if k == "Kc":
            st = "ждёт решения предыдущего" if "S1" not in d else ("не требуется" if not (tip(d) and d["S1"]["accepted"]) else "к счёту")
        out.append({"id": k, "status": st})
        wait = wait or st == "к счёту"
    return out


def next_ids() -> list:
    return [r["id"] for r in status() if r["status"] == "к счёту"][:1]


def cfg_of(k: str):
    return S.cfg_of(k, tip() if k == "Kc" else None)


def base_raw() -> list:
    return sel.raw_frames([[p] for p in S.BASE_FILES], S.H)


def base_fin() -> list:
    return sel.final_frames(base_raw(), S.BASE_KL, S.BASE_LABEL, S.H)


def raw_of(k: str) -> list:
    return sel.raw_frames([[p] for p in S.files(k)], S.H)


def fin_of(k: str) -> list:
    d = {r["id"]: r for r in load()}
    return sel.final_frames(raw_of(k), d[k]["pick"], f"{S.PREFIX}.{k}", S.H)


def last_accepted() -> str | None:
    ok = [r["id"] for r in status() if r["status"] == "принята"]
    return ok[-1] if ok else None


def decide(k: str) -> dict:
    """Решение (42) для ступени k: только в состоянии «к счёту», при регистрации всех пар и готовом ряде; запись один раз."""
    row = next((r for r in status() if r["id"] == k), None)
    if row is None or row["status"] != "к счёту":
        raise SystemExit(f"{k}: решение недопустимо (состояние: {row['status'] if row else 'нет такой'}) — ничего не записано")
    cfg = cfg_of(k)
    miss = [i for i in [f"{S.PREFIX}.{k}"] + [f"{S.PREFIX}.{k}.{v}" for v in sel.VARIANTS] if i not in reg.have(S.H)]
    if miss or not all(p.exists() for p in S.files(k)):
        raise SystemExit(f"{k}: не зарегистрировано {miss} или нет ряда — ничего не записано")
    S.registered(k, cfg)
    prev = last_accepted()
    d = {"id": k, "tip": tip() if k == "Kc" else None, "cfg": cfg.__dict__} | sel.evaluate(raw_of(k), f"{S.PREFIX}.{k}", base_fin(), fin_of(prev) if prev else None, S.H)
    d["prev"] = prev
    d["series_sha"] = reg.sha_files(S.files(k))
    reg.save_decision(S.DECISIONS, d)
    return d


def complexity(k: str) -> dict:
    """(43) по метаданным ряда: листья на модель, входы, число моделей (якорей × зёрен), деревья."""
    import json
    import numpy as np
    m = json.loads((S.OUT / "K3_control_h22.json" if k == "K3" else S.meta_path(k)).read_text())
    md = m["models"]
    lv, tr = [x["leaves"] for x in md], [x["trees"] for x in md]
    return {"leaves_model": float(np.mean(lv)), "leaves_min": min(lv), "leaves_max": max(lv), "features": 1, "n_models": len(md), "depth": m["cfg"]["depth"],
            "trees_mean": float(np.mean(tr)), "fit_sec": float(np.median([x["fit_sec"] for x in md])), "pred_sec": float(np.median([x["pred_sec_sber"] for x in md]))}


def recommended(cx: dict) -> str:
    """Простейшая принятая по (43): меньше листьев на модель, затем входов, затем моделей; иначе база K3. `cx` — id → сложность."""
    ok = [r["id"] for r in status() if r["status"] == "принята"]
    return min(ok, key=lambda k: (round(cx[k]["leaves_model"]), cx[k]["features"], cx[k]["n_models"])) if ok else "K3"
