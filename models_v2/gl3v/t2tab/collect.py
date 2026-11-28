"""Сбор изменяемых источников в снимок: манифесты FIX_h*.json, STAT/SLOZHNOST.csv и метаданные рядов моделей.

Снимок пишется при `--write` вместе с sha живых файлов; `--check` строит таблицы из снимка и от поздних переизданий манифестов не зависит."""
from __future__ import annotations

import csv
import json

from . import src

R = src.ROOT / "data/regen/gl3v"
YEARS_OK = tuple(str(y) for y in range(2017, 2026))  # годы ≥ 2026 из метаданных не берутся
LGB_BASE = {"T3-FULL": "T3/T3-FULL.h{h}", "T3c5.U5": "T3/T3c5.U5.full.h{h}", "T3c5.F2f": "T3/T3c5.RG4f.full.h{h}",
            "T3c3.F3": "T3/T3c3.NOES.full.h{h}", "US.L4": "U/Us.L4.h{h}"}  # F2f = геом. среднее зёрен RG4f, F3 = NOES (T3/C5, T3/C3 карточки)
XGB_KEYS = ("max_depth", "learning_rate", "min_child_weight", "subsample", "colsample_bytree", "reg_alpha", "reg_lambda",
            "n_estimators", "early_stopping_rounds")
LOSS_KEYS = ("objective", "eval_metric")  # заданы ли явно в параметрах XGBoost (иначе — умолчание reg:squarederror / rmse)
HP_KEYS = ("num_leaves", "min_child_samples", "learning_rate", "subsample", "colsample_bytree", "reg_alpha", "reg_lambda")


def _by_year(sp: dict) -> dict:
    return {y: {k: x[k] for k in HP_KEYS if k in x} for y, x in sp.get("hp_by_year", {}).items() if y in YEARS_OK}


def fix_extract(h: int) -> dict:
    d = json.loads(src.FIX[h].read_text())
    keep = ("series_id", "model", "role", "recommended", "kl", "n_inputs", "m17_full_cal", "m17_full_raw", "code_sha", "team")
    return {"commit": d["commit"], "v": d["v"], "versions": [{k: v.get(k) for k in keep} for v in d["versions"]]}


def slozhnost() -> list:
    with open(src.SLOZHNOST, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _meta_spec(sid: str, h: int):
    for sub in ("T2", "U"):
        p = R / sub / f"{sid}_h{h}_meta.json"
        if p.exists():
            return json.loads(p.read_text()), src.rel(p)
    return None, None


def xgb_hp(v: dict, h: int, slo: list) -> dict:
    meta, path = _meta_spec(v["series_id"], h)
    out = {"model": "XGBoost", "meta": path}
    if meta is None:
        return {**out, "hp_kind": "нет файла метаданных ряда", "hp": {}}
    sp = meta["spec"]
    out["spec"] = {k: sp[k] for k in ("feat", "cols8", "split", "hp", "trees", "target", "level")}
    out["xgboost"] = meta.get("xgboost")
    if sp["hp"] == "json":
        pj = src.ROOT / f"moex_volatility/models/xgboost/params_h{h}.json"
        j = json.loads(pj.read_text())
        out["hp_kind"], out["hp_src"] = "json диссертации", src.rel(pj)
        out["hp"] = {k: j[k] for k in XGB_KEYS if k in j}
        out["explicit_loss_keys"] = [k for k in LOSS_KEYS if k in j]
    else:
        p = src.GL / "t2/spec.py"
        h0 = src.literal(p, "H0")
        out["hp_kind"], out["hp_src"] = "H0 (t2/spec.py)", src.rel(p)
        out["hp"] = {**h0, "n_estimators": 1000 if sp["trees"] == "es1000" else None}
        out["explicit_loss_keys"] = [k for k in LOSS_KEYS if k in h0]
    r = [x for x in slo if x["h"] == str(h) and x["model"] == "XGBoost" and x["version"] == v["series_id"] and x["role"] == v["role"]]
    out["trees"] = {k: r[0][f"trees_{k}"] for k in ("mean", "min", "max")} if r else {}
    return out


def lgb_hp(v: dict, h: int) -> dict:
    base = LGB_BASE.get(v["series_id"])
    out = {"model": "LightGBM"}
    p = R / (base.format(h=h) + ".s42.json") if base else None
    if p is None or not p.exists():
        return {**out, "hp_kind": "нет файла метаданных ряда", "hp": {}}
    d = json.loads(p.read_text())
    sp = d["spec"]
    by = _by_year(sp)
    note = "по годам шагов (метаданные ряда)"
    if not by and not sp.get("hp"):  # hp пусты ⇒ t3/core.py:43 берёт params_h{h}.json диссертации
        pj = src.ROOT / f"moex_volatility/models/lightgbm/params_h{h}.json"
        by = {"2022": {k: v for k, v in json.loads(pj.read_text()).items() if k in HP_KEYS}}
        note = f"hp пусты в метаданных ряда ⇒ json диссертации {src.rel(pj)} (t3/core.py:43)"
        out["hp_src"] = src.rel(pj)
    lj = src.ROOT / f"moex_volatility/models/lightgbm/params_h{h}.json"  # база параметров t3/core.py:load_params: есть ли в ней явные objective / metric
    out["loss_json"] = src.rel(lj)
    out["explicit_loss_keys"] = [k for k in (*LOSS_KEYS, "metric") if k in json.loads(lj.read_text())]
    trees = [s["n_trees"] for s in d["steps"] if str(s["year"]) in YEARS_OK and s.get("n_trees") is not None]
    out.update(meta=src.rel(p), hp_kind=note, hp_by_year=by, lightgbm=d.get("lightgbm"), kind=d.get("kind"), ntrees=sp.get("ntrees"),
               spec={k: sp.get(k) for k in ("boost", "feat", "split", "esy", "metric")},
               n_features=d.get("n_features") or len(d.get("features") or []),
               trees={"mean": sum(trees) / len(trees), "min": min(trees), "max": max(trees)} if trees else {})
    out["hp"] = by.get("2022") or {}
    return out


def hp_rows(fx: dict, slo: list) -> list:
    rows = []
    for h in src.HORIZONS:
        for v in fx[str(h)]["versions"]:
            if v["model"] not in ("XGBoost", "LightGBM") or not (v["role"] in ("exact", "simple") or v["recommended"]):
                continue
            body = xgb_hp(v, h, slo) if v["model"] == "XGBoost" else lgb_hp(v, h)
            rows.append({"h": h, **{k: v[k] for k in ("series_id", "role", "recommended", "kl", "n_inputs")}, **body})
    return rows


def collect() -> dict:
    fx = {str(h): fix_extract(h) for h in src.HORIZONS}
    slo = slozhnost()
    return {"fix": fx, "slozhnost": slo, "hp": hp_rows(fx, slo)}
