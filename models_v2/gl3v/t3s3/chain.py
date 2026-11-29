"""T3S3: порядок G250 → ABL (диагностика, без решения) → S1; решения (42) против базы `T3S2.R2` + КЛ1; сложность (43).

G250 регистрируется и считается первой; ABL и S1 — после решения G250 (S1 — поверх G250, если принята, иначе поверх R2). Решение пишется один раз в `S3_DECISIONS.json`;
регистрация обязана быть раньше расчёта (проверяет `run compute`) и раньше решения. База не накапливает малые потери: каждая ступень сравнивается с R2 + КЛ1.
"""
from __future__ import annotations

import json

import numpy as np

from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t3s3 import spec as S


def load() -> list:
    return reg.load_decisions(S.DECISIONS)


def _dec() -> dict:
    return {r["id"]: r for r in load()}


def status() -> list:
    """Строки по порядку: id, состояние (принята | не принята | посчитана | к счёту | ждёт решения предыдущего), решение."""
    d, out = _dec(), []
    for k in S.ORDER:
        if k in d:
            st = "посчитана (диагностика)" if k == "ABL" else ("принята" if d[k]["accepted"] else "не принята")
            out.append({"id": k, "status": st, "decision": d[k]})
            continue
        prev = [x for x in S.ORDER[:S.ORDER.index(k)] if x not in d]
        out.append({"id": k, "status": "к счёту" if not prev else "ждёт решения предыдущего"})
    return out


def next_ids() -> list:
    return [r["id"] for r in status() if r["status"] == "к счёту"][:1]


def cfg_of(k: str):
    return S.cfg_of(k, bool(_dec().get("G250", {}).get("accepted")))


def base_raw(window: str = "dev") -> list:
    fs = [[a] + ([b] if window == "full" else []) for a, b in zip(S.BASE_FILES["dev"], S.BASE_FILES["add"])]
    return sel.raw_frames(fs, S.H)


def base_fin(window: str = "dev") -> list:
    return sel.final_frames(base_raw(window), S.BASE_KL, S.BASE_LABEL, S.H)


def raw_of(k: str, window: str = "dev") -> list:
    """Кадры ряда ступени: dev — шаги 2017–2021; full — плюс добавка 2022–2025 (только у принятых)."""
    seeds = cfg_of(k).seeds
    fs = [[a] + ([b] if window == "full" else []) for a, b in zip(S.files(k, "dev", seeds), S.files(k, "add", seeds))]
    return sel.raw_frames(fs, S.H)


def fin_of(k: str, window: str = "dev", kl: str | None = None) -> list:
    return sel.final_frames(raw_of(k, window), kl or _dec()[k]["pick"], S.label(k), S.H)


def last_accepted() -> str | None:
    ok = [r["id"] for r in status() if r["status"] == "принята"]
    return ok[-1] if ok else None


def decide(k: str) -> dict:
    """Решение (42) для ступени k: в состоянии «к счёту», при регистрации пар и готовом ряде dev; запись один раз. ABL — диагностика: без калибровки собственной, с КЛ G250."""
    row = next((r for r in status() if r["id"] == k), None)
    if row is None or row["status"] != "к счёту":
        raise SystemExit(f"{k}: решение недопустимо (состояние: {row['status'] if row else 'нет такой'}) — ничего не записано")
    cfg = cfg_of(k)
    need = [f"{S.PREFIX}.{S.rid(k)}"] + ([] if k == "ABL" else [f"{S.PREFIX}.{S.rid(k)}.{v}" for v in sel.VARIANTS])
    miss = [i for i in need if i not in reg.have(S.H)]
    if miss or not all(p.exists() for p in S.files(k, "dev", cfg.seeds)):
        raise SystemExit(f"{k}: не зарегистрировано {miss} или нет ряда — ничего не записано")
    raw, d = raw_of(k), {"id": k, "cfg": cfg.__dict__}
    if k == "ABL":
        g = _dec()["G250"]
        fin = sel.final_frames(raw, g["pick"], S.label(k), S.H)
        d |= {"pick": g["pick"], "ni": sel.ni(fin, base_fin(), S.H), "g250_vs_abl": sel.ni(fin_of("G250"), fin, S.H), "dev": sel.m17_pair(raw, fin, S.H, "dev"), "steady": sel.steadiness(fin, base_fin(), S.H), "accepted": False}
    else:
        prev = last_accepted()
        d |= sel.evaluate(raw, S.label(k), base_fin(), fin_of(prev) if prev else None, S.H) | {"prev": prev}
    d["series_sha"] = reg.sha_files(S.files(k, "dev", cfg.seeds))
    reg.save_decision(S.DECISIONS, d)
    return d


def models(k: str, stages: tuple = ("dev", "add")) -> list:
    """Модели ряда за 2017–2025 без повторов (модель якоря обслуживает два года): по одной записи на (зерно, год шага)."""
    if k == "B":
        ms = json.loads((S.OUT / "T3S3.h5.B_control.json").read_text())["models"]
    else:
        ms = [dict(m, seed=s) for st in stages for s in cfg_of(k).seeds if S.meta_path(k, st, s).exists() for m in json.loads(S.meta_path(k, st, s).read_text())["models"]]
    seen, out = set(), []
    for m in ms:
        key = (m["seed"], m["model_year"])
        if key not in seen:
            seen.add(key)
            out.append(m)
    return out


def complexity(k: str) -> dict:
    """(43): листья всех деревьев модели шага 2021 (зерно 42) и среднее по моделям, деревья, число моделей, время обучения и прогноза."""
    cfg = S.BASE_CFG if k == "B" else cfg_of(k)
    md = models(k)
    lv, tr = [m["leaves"] for m in md], [m["n_trees"] for m in md]
    m21 = [m for m in md if m["model_year"] == 2021 and m["seed"] == 42]
    return {"leaves_model": float(np.mean(lv)), "leaves_2021": m21[0]["leaves"], "leaves_min": min(lv), "leaves_max": max(lv), "features": 23, "n_models": len(md) // len(cfg.seeds), "seeds": len(cfg.seeds),
            "trees_mean": float(np.mean(tr)), "trees_min": min(tr), "trees_max": max(tr), "fit_sec": float(np.median([m["fit_sec"] for m in md])),
            "pred_sec": float(np.median([m["pred_sec_sber"] for m in md if "pred_sec_sber" in m])), "n_fit_2021": m21[0]["n_fit"]}


def simple_key(c: dict) -> tuple:
    """(43): листья всех деревьев версии = листьев на модель × число зёрен (одно зерно — упрощение вычислений, (115) а); затем входы, затем моделей."""
    return (round(c["leaves_model"] * c["seeds"]), c["features"], c["n_models"])


def recommended(cx: dict) -> str:
    """Простейшая принятая по (43); иначе база R2."""
    ok = [r["id"] for r in status() if r["status"] == "принята"]
    return min(ok, key=lambda k: simple_key(cx[k])) if ok else "B"
