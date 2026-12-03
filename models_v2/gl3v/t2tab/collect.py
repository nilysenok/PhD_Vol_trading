"""Сбор изменяемых источников в снимок: манифесты FIX_h*.json, STAT/SLOZHNOST.csv и метаданные рядов моделей.

Снимок пишется при `--write` вместе с sha живых файлов; `--check` строит таблицы из снимка и от поздних переизданий манифестов не зависит."""
from __future__ import annotations

import csv
import json
import re

from models_v2.gl3v.t3 import eng

from . import src, t_fitcfg

R = src.ROOT / "data/regen/gl3v"
HP_KEYS = ("num_leaves", "learning_rate", "subsample", "colsample_bytree", "min_child_samples", "reg_alpha", "reg_lambda")  # строки HP таблицы 2.8 (без n_estimators)
YEARS_OK = tuple(str(y) for y in range(2017, 2026))  # годы ≥ 2026 из метаданных не берутся
LGB_BASE = {"T3-FULL": "T3/T3-FULL.h{h}", "T3c5.U5": "T3/T3c5.U5.full.h{h}", "T3c5.F2f": "T3/T3c5.RG4f.full.h{h}",
            "T3c3.F3": "T3/T3c3.NOES.full.h{h}", "US.L4": "U/Us.L4.h{h}"}  # F2f = геом. среднее зёрен RG4f, F3 = NOES (T3/C5, T3/C3 карточки)
_P = "models_v2/gl3v/"
_LJ = "moex_volatility/models/lightgbm/params_h{h}.json"
# файлы кода по ячейкам (целевая функция; метрика отбора): F3 — fit_noes без eval_set, F2f — c2core.fit_one с ES (Л18-К3)
CODE_ROW_SRC = {"T3c3.F3": ((_LJ, _P + "t3/core.py", _P + "t3/eng.py", _P + "t3/c2core.py", _P + "t3c3/fit.py"), (_LJ, _P + "t3/eng.py", _P + "t3c3/fit.py")),
                "T3c5.F2f": ((_LJ, _P + "t3/core.py", _P + "t3/c2core.py", _P + "t3/eng.py"), (_P + "t3/core.py", _P + "t3/c2core.py", _P + "t3/eng.py"))}
STATE_SRC = {"T3S2.R2": ("T3/T3S2.R2.h{h}.s42.json", "T3/T3S2.R2.full.h{h}.s42.json")}  # ряды с `state` в метаданных: спецификация и HP — от US.L4 (t3s2/spec.py::spec_of)
CFG_SRC = {"UPR8.LG5.GF175": "UPR8/UPR8.LG5.GF175_dev_s42.json",  # метаданные без spec и HP: есть cfg.refit
           "T2S5.S1": "T2/T2S5.S1_h1_dev_s42.json",  # метаданные есть (cfg, hp, models[].trees), файла `{sid}_h{h}_meta.json` нет
           "T2S2.D1": "U/T2S2/D1_h5.json",  # id внутри = T2S2.D1, h = 5, cfg.refit = 1
           "T2S4.Kc": "U/T2S4/Kc_h22.json"}  # id внутри = T2S4.Kc, h = 22, cfg.refit = 2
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
        return _cfg_only(v["series_id"], h, out)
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


def _state_source(sid: str, h: int):
    """Ряд с `state` (R2): метаданные dev и full, спецификация US.L4, HP «common» = HP шага 2022 для всех лет (`t3s2/spec.py::spec_of`)."""
    pd_, pf = (R / t.format(h=h) for t in STATE_SRC[sid])
    dev, full = json.loads(pd_.read_text()), json.loads(pf.read_text())
    st = dev["state"]
    if st != full["state"] or st["hp"] != "common" or any(st[k] is not None for k in ("feat", "trees", "mcs")):
        raise SystemExit(f"{sid}: состояние {st} не разобрано collect.py (ожидали hp=common, feat/trees/mcs не заданы)")
    pu = R / (LGB_BASE["US.L4"].format(h=h) + ".s42.json")
    sp = json.loads(pu.read_text())["spec"]
    s2 = src.GL / "t3s2/spec.py"  # годы «common» — из текста spec_of (`for y in range(a, b)`), не литерал генератора
    m = re.search(r'if state\["hp"\] == "common":(?:(?!\n    if ).)*?for y in range\((\d+), (\d+)\)', s2.read_text(encoding="utf-8"), re.S)
    if not m:
        raise SystemExit("t3s2/spec.py::spec_of: ветка hp == common не разобрана collect.py")
    y0, y1 = int(m.group(1)), int(m.group(2)) - 1
    sp["hp_by_year"] = {str(y): dict(sp["hp_by_year"]["2022"]) for y in range(y0, y1 + 1)}
    dv, fl, us = src.rel(pd_), src.rel(pf), src.rel(pu)
    spc, eng, fit = src.rel(s2), src.rel(src.GL / "t3/eng.py"), src.rel(src.GL / "t3s2/fit.py")
    core = src.rel(src.GL / "t3/core.py")
    lj = src.rel(src.ROOT / f"moex_volatility/models/lightgbm/params_h{h}.json")
    both = f"{dv}; {fl}"  # число деревьев — шаги dev (2017–2021) и full (2022–2025) ряда; признаки и КЛ — из манифеста FIX
    row_src = {"n_estimators": both, "число признаков": src.rel(src.FIX[h]), "калибровка (КЛ)": src.rel(src.FIX[h]),
               "целевая функция": f"{lj}; {us}; {core}; {eng}; {fit}", "метрика отбора": f"{us}; {spc}; {core}; {eng}; {fit}", "окна обучения и переобучение": f"{dv}; {us}",
               "происхождение значений параметров": f"{dv}; {us}; {spc}", **{k: f"{dv}; {us}; {spc}" for k in HP_KEYS}}
    ex = {"meta": dv, "meta_more": [fl, us], "hp_src": us, "row_src": row_src, "hp_years": f"{y0}–{y1}", "retr": int(st["retr"]), "retr_src": "state.retr в метаданных ряда",
          "hp_common": True, "note": f"state.hp = common в метаданных ряда ⇒ HP шага 2022 из spec.hp_by_year ряда {src.rel(pu)} (t3s2/spec.py:spec_of)"}
    return dev, sp, dev["steps"] + full["steps"], ex


def _lgb_source(sid: str, h: int):
    if sid in STATE_SRC:
        return _state_source(sid, h)
    base = LGB_BASE.get(sid)
    p = R / (base.format(h=h) + ".s42.json") if base else None
    if p is None or not p.exists():
        return None
    d = json.loads(p.read_text())
    return d, d["spec"], d["steps"], {"meta": src.rel(p)}


def _cfg_path(sid: str):
    """Метаданные ряда без spec (только cfg) лежат в UPR8/UPR10/UPR11 как `{sid}_dev_s42.json` или `{sid}.dev.s42.json`."""
    for sub in ("UPR8", "UPR10", "UPR11"):
        for name in (f"{sid}_dev_s42.json", f"{sid}.dev.s42.json"):
            if (R / sub / name).exists():
                return R / sub / name
    return CFG_SRC.get(sid) and R / CFG_SRC[sid]


def _cfg_only(sid: str, h: int, out: dict) -> dict:
    p = _cfg_path(sid)
    if p is None or not p.exists():
        return {**out, "hp_kind": "нет файла метаданных ряда", "hp": {}}
    d = json.loads(p.read_text())
    cfg = d.get("cfg") or {}
    note = f"метаданные ряда {src.rel(p)}; значения в таблицу не перенесены (перенос — до следующей заморозки, толкование (147) г)"
    ret = {"retr": int(cfg["refit"]), "retr_src": "cfg.refit в метаданных ряда"} if cfg.get("refit") is not None else {"retr": None}  # cfg.refit не задан: период переобучения не утверждается
    ex = t_fitcfg.cfg_extra(out, d, cfg, sid, h, src.rel(p))  # путь обучения: ранняя остановка, цель, явные objective/metric (t_fitcfg)
    return {**out, "hp": {}, "meta": src.rel(p), out["model"].lower(): d.get(out["model"].lower()), **ret, "hp_kind": note, "hp_moved": True, **ex}


def lgb_hp(v: dict, h: int) -> dict:
    out = {"model": "LightGBM"}
    s = _lgb_source(v["series_id"], h)
    if s is None:
        return _cfg_only(v["series_id"], h, out)
    d, sp, steps, ex = s
    by = _by_year(sp)
    note = ex.pop("note", "по годам шагов (метаданные ряда)")
    out.update({k: x for k, x in ex.items() if k != "meta"})
    if not by and not sp.get("hp"):  # hp пусты ⇒ t3/core.py:43 берёт params_h{h}.json диссертации
        pj = src.ROOT / f"moex_volatility/models/lightgbm/params_h{h}.json"
        by = {"2022": {k: v for k, v in json.loads(pj.read_text()).items() if k in HP_KEYS}}
        note = f"hp пусты в метаданных ряда ⇒ json диссертации {src.rel(pj)} (t3/core.py:43)"
        out["hp_src"] = src.rel(pj)
    lj = src.ROOT / f"moex_volatility/models/lightgbm/params_h{h}.json"  # база параметров t3/core.py:load_params: есть ли в ней явные objective / metric
    out["loss_json"] = src.rel(lj)
    out["explicit_loss_keys"] = [k for k in (*LOSS_KEYS, "metric") if k in json.loads(lj.read_text())]
    pm = eng._params(sp, h, 42, 2018)  # фактические параметры пути (t3/eng.py: _params), а не только json диссертации
    out["path_metric"] = {"metric": pm.get("metric"), "objective_set": "objective" in pm, "spec_metric": sp.get("metric")}
    trees = [s["n_trees"] for s in steps if str(s["year"]) in YEARS_OK and s.get("n_trees") is not None]
    out.update(meta=ex["meta"], hp_kind=note, hp_by_year=by, lightgbm=d.get("lightgbm"), kind=d.get("kind"), ntrees=sp.get("ntrees"),
               spec={k: sp.get(k) for k in ("boost", "feat", "split", "esy", "metric")},
               n_features=d.get("n_features") or len(d.get("features") or []),
               trees={"mean": sum(trees) / len(trees), "min": min(trees), "max": max(trees)} if trees else {})
    out["hp"] = by.get("2022") or {}
    rs = {"n_estimators": ex["meta"], **out.get("row_src", {})}  # число деревьев — из шагов метаданных ряда, а не из json диссертации (hp_src)
    if v["series_id"] in CODE_ROW_SRC:  # ячейки «целевая функция» / «метрика отбора» названы по коду пути обучения версии, не только по метаданным
        rs.update({k: "; ".join([ex["meta"], *(f.format(h=h) for f in files)]) for k, files in zip(("целевая функция", "метрика отбора"), CODE_ROW_SRC[v["series_id"]])})
        yrs = sorted(int(s["year"]) for s in steps if str(s["year"]) in YEARS_OK and s.get("n_trees") is not None)
        out["trees_scope"] = f"шаги {yrs[0]}–{yrs[-1]}, зерно s{d.get('seed')}; другие шаги и зёрна в среднее не входят"
    if v["series_id"] == "T3c3.F3" and out.get("hp_src") == src.rel(lj):  # hp пусты ⇒ HP и их происхождение — json диссертации и t3/core.py:load_params
        rs["происхождение значений параметров"] = "; ".join([ex["meta"], src.rel(lj), _P + "t3/core.py"])
    if v["series_id"] == "T3c5.F2f":  # HP шагов 2022–2026 — медиана шагов 2018–2021 (t3c5/fit.py: hp_ext); шаги 2018–2021 — выбор S4a или RG4 от него
        org, files = t_fitcfg.f2f_origin(by, tuple(k for k in HP_KEYS if k != "n_estimators"))
        out["hp_origin"], out["meta_more"] = org, sorted({x for fs in files.values() for x in fs})
        rs.update({k: "; ".join([ex["meta"], _P + "t3c5/fit.py", _P + "t3/s4.py", *files[k], *([_P + "t3/c2core.py"] if org[k] == "rg4" else [])]) for k in org})
    out["row_src"] = rs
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
