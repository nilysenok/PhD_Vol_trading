"""Лист Р: чтение сохранённых рядов функциями проекта, служебные json (деревья, входы, гиперпараметры) и записанные числа для сверки. Только чтение, обучения нет.

Ряды — `t2s4.sel.raw_frames` (t⁺ из панели) и `sel.final_frames` (КЛ1 по закрытым парам, `kal.calc`); строки позже 2025 не материализуются (`stat.series.read_frame`).
Нет файла — ряда нет (`available` = False): узел помечается «ряда нет», шаг объединяется с соседним (отступление в отчёте).
"""
from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
R = ROOT / "data/regen/gl3v"
PRINT = ROOT / "moex_volatility/results/final/data/predictions_walkforward/xgboost_h5_annual.parquet"
FIX5 = ROOT / "docs/otchety/gl3v/FIX/FIX_h5.json"
STUPENI = ROOT / "docs/plany/lestnicy/XG5/rezultat/STUPENI.csv"
SEEDS = (42, 43, 44)
H = 5


def _seed_files(rel: str) -> list:
    return [[R / rel.format(s=s)] for s in SEEDS]


def _dev_add(prefix: str) -> list:
    return [[R / f"{prefix}_dev_s{s}.parquet", R / f"{prefix}_add_s{s}.parquet"] for s in SEEDS]


SERIES = {
    "PRINT": [[PRINT]],
    "T2FULLR2": _seed_files("T2/T2-FULL.r2_h5_s{s}.parquet"),
    "KVR2": _seed_files("U/T2U.Kv.r2_h5_s{s}.parquet"),
    "D1": _seed_files("U/T2S2/D1_h5_s{s}.parquet"),
    "K2": _dev_add("T2/T2S5.K2_h5"),
    "I5": _dev_add("UPR8/UPR8.XG5.I5"),
    "XL6": _dev_add("LEST/XG5/LEST.XG5.XL6"),
}
JSON_GLOB = {"K2": "T2/T2S5.K2_h5_*_s*.json", "I5": "UPR8/UPR8.XG5.I5_*_s*.json", "XL6": "LEST/XG5/LEST.XG5.XL6_*_s*.json",
             "I120": "UPR8/UPR8.XG1.I120_*_s*.json", "L6": "UPR8/UPR8.XG22.L6_*_s*.json"}  # I120 (h = 1), L6 (h = 22) — для проекта таблицы 2.8


def available(key: str) -> bool:
    return all(p.exists() for grp in SERIES[key] for p in grp)


def missing(key: str) -> list:
    return [str(p.relative_to(ROOT)) for grp in SERIES[key] for p in grp if not p.exists()]


def raw(key: str) -> list:
    """Исходные кадры зёрен (date, ticker, rv, f, tp) без калибровки."""
    from models_v2.gl3v.t2s4 import sel  # noqa: PLC0415
    return sel.raw_frames(SERIES[key], H)


KL_OF_VARIANT = {"raw": "KL0", "kl1": "KL1", "kl4": "KL4"}  # kl4 — калибровка, записанная в манифесте у T2-FULL.r2 (показывается отдельной графой)


def frames(key: str, variant: str) -> list:
    """Кадры зёрен ряда: raw — без калибровки (КЛ0), kl1 — КЛ1, kl4 — КЛ4 по закрытым парам (`sel.final_frames`)."""
    from models_v2.gl3v.t2s4 import sel  # noqa: PLC0415
    return sel.final_frames(raw(key), KL_OF_VARIANT[variant], key, H)


def keysets(any_key: str) -> dict:
    """Ключи окон: dev — строгие ключи dev-панели (t⁺ ≤ 31.12.2021); full_strict — t⁺ ≤ 31.12.2025 (по tp ряда); full и 2022–2025 — по годам, без ключей."""
    from models_v2.gl3v.common import m17_extra  # noqa: PLC0415
    r = raw(any_key)[0]
    ok = r[r["tp"] <= pd.Timestamp("2025-12-31")]
    return {"dev": m17_extra.strict_keys(H), "full_strict": pd.MultiIndex.from_frame(ok[["date", "ticker"]])}


def _fmt(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def unique_models(ms: list) -> list:
    """Пары (json, модель) без повторов по (якорь, зерно): якорь 2021 записан и в dev-, и в add-json (повторное обучение для сверки детерминизма), в счёт он входит один раз.
    Повтор с иным числом деревьев или листьев — отказ (ValueError): это не повтор."""
    seen = {}
    for j in ms:
        for m in j["models"]:
            k = (m["anchor"], m["seed"])
            if k in seen and (seen[k][1]["trees"], seen[k][1]["leaves"]) != (m["trees"], m["leaves"]):
                raise ValueError(f"якорь {k[0]}, зерно {k[1]}: повторная запись модели не совпала с первой")
            seen.setdefault(k, (j, m))
    return list(seen.values())


def summarize(ms: list) -> dict:
    """Сводка по служебным json (dev + добавка, все зёрна): деревья, листья, входы, гиперпараметры, потолок, переоценка. Чистая функция от разобранных json; модели — уникальные по (якорь, зерно)."""
    mods = unique_models(ms)
    trees, leaves = [m["trees"] for _, m in mods], [m["leaves"] for _, m in mods]
    if "features_all" in ms[0]:  # I5: входы по индексам cols на каждой модели
        sets = [frozenset(j["features_all"][i] for i in m["cols"]) for j, m in mods]
    else:
        sets = [frozenset(j["features"]) for j, _ in mods]
    common, union = frozenset.intersection(*sets), frozenset.union(*sets)
    cfg = ms[0]["cfg"]
    return {"n_models": len(mods), "trees_mean": sum(trees) / len(trees), "trees_min": min(trees), "trees_max": max(trees),
            "leaves_mean": sum(leaves) / len(leaves), "common_inputs": sorted(common), "union_inputs": sorted(union), "n_inputs_models": sorted({len(s) for s in sets}),
            "hp": ms[0]["hp"], "cap": cfg["cap"], "depth": cfg["depth"], "refit": cfg["refit"], "seeds": sorted({j["seed"] for j in ms}), "cfg": cfg, "n_common": len(common), "n_union": len(union)}


def meta(key: str) -> dict:
    """Сводка по служебным json ряда (`summarize`) с путями файлов. Нет json — {}."""
    fs = sorted(glob.glob(str(R / JSON_GLOB.get(key, "-"))))
    if not fs:
        return {}
    out = summarize([json.loads(Path(f).read_text(encoding="utf-8")) for f in fs])
    out.update({"files": [str(Path(f).relative_to(ROOT)) for f in fs], "dev_file": str(Path(sorted(f for f in fs if "_dev_s42" in f)[0]).relative_to(ROOT))})
    return out


def trees_text(m: dict) -> str:
    return f"{_fmt(m['trees_mean'])} ({m['trees_min']}–{m['trees_max']}) по {m['n_models']} моделям (якорь × зерно, dev + 2022–2025); листьев {_fmt(m['leaves_mean'], 0)}"


def inputs_text(m: dict) -> str:
    c, u = m["common_inputs"], m["union_inputs"]
    return ", ".join(c) if c == u else f"общие для всех якорей: {', '.join(c)}; вместе по якорям: {', '.join(u)} ({'/'.join(map(str, m['n_inputs_models']))} входов на модель)"


def hp_text(hp: dict) -> str:
    keys = ("max_depth", "learning_rate", "subsample", "colsample_bytree", "colsample_bylevel", "min_child_weight", "reg_alpha", "reg_lambda", "gamma")
    return ", ".join(f"{k} {hp[k]:.6g}" for k in keys if k in hp)


def print_hp() -> dict:
    return json.loads((ROOT / "moex_volatility/models/xgboost/params_h5.json").read_text(encoding="utf-8"))


def manifest() -> dict:
    """Версии FIX_h5.json по series_id."""
    return {v["series_id"]: v for v in json.loads(FIX5.read_text(encoding="utf-8"))["versions"]}


def stupeni() -> dict:
    """Записанные М17 лестницы XG5 (`STUPENI.csv`, запятая как десятичный знак): {id: (dev, full)}."""
    out = {}
    with open(STUPENI, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["id"]] = (float(r["М17_dev"].replace(",", ".")) if r["М17_dev"] else None, float(r["М17_full"].replace(",", ".")) if r["М17_full"] else None)
    return out
