"""Таблица 2.8 (docx 2.6): гиперпараметры бустингов по трём горизонтам — диапазоны первоначальные, диапазоны поиска и итоговые значения."""
from __future__ import annotations

import math

from . import src, t_loss

XGB_MAP = (("max_depth", "max_depth"), ("n_estimators", "n_estimators"), ("learning_rate", "learning_rate"),
           ("subsample", "subsample"), ("colsample_bytree", "colsample_bytree"), ("min_child_weight", "min_child_weight"),
           ("reg_alpha", "reg_alpha"), ("reg_lambda", "reg_lambda"))
LGB_MAP = (("max_depth / num_leaves", "num_leaves"), ("n_estimators", "n_estimators"), ("learning_rate", "learning_rate"),
           ("subsample / bagging_fraction", "subsample"), ("colsample_bytree / feature_fraction", "colsample_bytree"),
           ("min_child_weight / min_data_in_leaf", "min_child_samples"), ("reg_alpha (L1)", "reg_alpha"), ("reg_lambda (L2)", "reg_lambda"))
XGB_ORIG_LABEL = {"max_depth": "max_depth / num_leaves", "n_estimators": "n_estimators", "learning_rate": "learning_rate",
                  "subsample": "subsample / bagging_fraction", "colsample_bytree": "colsample_bytree / feature_fraction",
                  "min_child_weight": "min_child_weight / min_data_in_leaf", "reg_alpha": "reg_alpha (L1)", "reg_lambda": "reg_lambda (L2)"}
SPLIT_GLOSS = {"p1": "блок Y−1: обучение t⁺ ≤ 31.12.(Y−2), ранняя остановка на годе Y−1 (t⁺ ≤ 31.12.(Y−1)), без дообучения",
               "p0": "как p1 + дообучение на t⁺ ≤ 31.12.(Y−1)", "diss": "год t < Y−1, ранняя остановка на годе Y−1"}


def _fmt(x) -> str:
    return f"{x:.6g}" if isinstance(x, float) else str(x)


def _orig() -> dict:
    return {lab.split(": ", 1)[1]: v for lab, v in src.ishodnye("Таблица 2.6")}


def _search() -> tuple:
    xr = {n: f"{lo}–{hi} ({kind})" for n, kind, lo, hi in src.literal(src.GL / "t2/spec.py", "RANGES")}
    lr = {k: f"{v[0]}–{v[1]} ({v[2]})" for k, v in src.literal(src.GL / "t3/s4.py", "AXES")["S4a"].items()}
    return xr, lr


def _trees(r: dict) -> str:
    t = r.get("trees") or {}
    return f"среднее {_fmt(float(t['mean']))} (мин {t['min']}, макс {t['max']})" if t.get("mean") not in (None, "") else "нет данных"


MOVED = "в таблицу не перенесено; см. метаданные ряда"  # ряды с метаданными cfg/hp: значения HP и деревьев не переносятся (толкование (147) г)


def _lgb_actual(r: dict, key: str) -> str:
    if r.get("hp_moved"):
        return MOVED
    by = r.get("hp_by_year", {})
    if key == "n_estimators":
        return _trees(r) + (f" ({r['trees_scope']})" if r.get("trees_scope") else "")
    v = by.get("2022", {}).get(key)
    if r.get("hp_common"):  # state.hp = common: один набор на все годы, медианы выборов шагов нет
        yrs = r.get("hp_years", "—")  # годы — из текста spec_of (collect.py), не литерал
        return _fmt(v) + f" (одно значение на все годы {yrs}: state.hp = common в метаданных ряда ⇒ t3s2/spec.py:spec_of копирует HP шага 2022 US.L4 на эти годы)" if v is not None else "нет в метаданных"
    dev = [by[y][key] for y in ("2018", "2019", "2020", "2021") if y in by and key in by[y]]
    rng = f"; по годам 2018–2021: {_fmt(min(dev))}…{_fmt(max(dev))}" if dev else ""
    return (_fmt(v) + center_label(v, dev, key, (r.get("hp_origin") or {}).get(key)) + rng) if v is not None else "нет в метаданных"


ORIGIN = {"s4a": "значение шага = выбор S4a этого года, поле winner файла S4_h1_S4a_Y<год>.json",
          "rg4": "значение шага = выбор S4a этого года, пересчитанный RG4 (t3/c2core.py, RG: num_leaves/2, min_child_samples×2, learning_rate×0,5; значения — hp_by_year файла chain_h1.json)"}
LOG_KEYS = ("num_leaves", "min_child_samples", "learning_rate", "reg_alpha", "reg_lambda")  # как `t3/s4.py:med_hp`


def med_hp(vals: list, key: str) -> float:
    """Медиана выборов шагов (как `t3/s4.py:med_hp`): лог-шкала для LOG_KEYS (среднее двух средних в логарифме), целые — округление."""
    lg = key in LOG_KEYS
    xs = sorted(math.log(x) if lg else float(x) for x in vals)
    n = len(xs)
    m = xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2
    m = math.exp(m) if lg else m
    return float(round(m)) if key in ("num_leaves", "min_child_samples") else m


def center_label(v, dev: list, key: str, org: str | None = None) -> str:
    """Подпись центрального значения по факту: шаги 2022–2026 берут медиану значений шагов 2018–2021 (t3c5/fit.py: hp_ext; t3/s4.py: med_hp); равенство проверяется пересчётом.
    Происхождение значений шагов 2018–2021 (org) — по файлам (t_fitcfg.f2f_origin); без него о выборе по окнам ничего не утверждается."""
    if dev and math.isclose(float(v), med_hp(dev, key), rel_tol=1e-9):
        return f" (шаги 2022–2026: медиана значений шагов 2018–2021 в метаданных ряда (t3c5/fit.py: hp_ext; t3/s4.py: med_hp); {ORIGIN[org]})" if org else " (шаги 2022–2026: медиана значений шагов 2018–2021 в метаданных ряда)"
    return " (значение шага 2022; не совпало с медианой выборов 2018–2021)" if dev else ""


def _xgb_actual(r: dict, key: str) -> str:
    if r.get("hp_moved"):
        return MOVED
    hp = r.get("hp", {})
    if key == "n_estimators":
        cap = hp.get("n_estimators")
        return f"потолок {cap}; фактически деревьев {_trees(r)}" if cap else f"фактически деревьев {_trees(r)}"
    return _fmt(hp[key]) if key in hp and hp[key] is not None else "нет в метаданных"


def t28(hp: list) -> list:
    o, (xr, lr) = _orig(), _search()
    facts, rows = t_loss.code_facts(), []
    for r in hp:
        mp = XGB_MAP if r["model"] == "XGBoost" else LGB_MAP
        for lab, key in mp:
            ol = XGB_ORIG_LABEL[lab] if r["model"] == "XGBoost" else lab
            rows.append({"h": r["h"], "model": r["model"], "series_id": r["series_id"], "role": r["role"],
                         "recommended": "да" if r["recommended"] else "нет", "parameter": key,
                         "original_range": o[ol][r["model"]], "search_range": (xr if r["model"] == "XGBoost" else lr).get(key, "—"),
                         "actual": _xgb_actual(r, key) if r["model"] == "XGBoost" else _lgb_actual(r, key),
                         "actual_source": r.get("row_src", {}).get(key) or r.get("hp_src") or r.get("meta") or "нет", "docx_number": "2.6"})
        rows += _extra(r, o, facts)
    return rows


def _extra(r: dict, o: dict, facts: dict) -> list:
    sp = r.get("spec") or {}
    base = {"h": r["h"], "model": r["model"], "series_id": r["series_id"], "role": r["role"],
            "recommended": "да" if r["recommended"] else "нет", "search_range": "", "actual_source": r.get("meta") or "нет",
            "docx_number": "2.6"}
    obj, met = (t_loss.xgb if r["model"] == "XGBoost" else t_loss.lgb)(r, facts)
    retr = r.get("retr", 1)
    step = ("один год; период переобучения не утверждается (cfg.refit в метаданных ряда не задан)" if retr is None else
            "один год (переобучение раз в год)" if int(retr) == 1 else f"один год; переобучение каждые {int(retr)} г. ({r['retr_src']})")
    items = [("число признаков", "", _fmt(r["n_inputs"]) if r["n_inputs"] is not None else "нет"),
             ("калибровка (КЛ)", "нет", r["kl"] or "нет"),
             ("целевая функция", o["Целевая функция"][r["model"]], obj),
             ("метрика отбора", o["Метрика отбора"][r["model"]], met),
             ("окна обучения и переобучение", "не указано",
              SPLIT_GLOSS.get(sp.get("split"), f"split={sp.get('split') or 'не задан в метаданных'}") + "; шаг — " + step),
             ("происхождение значений параметров", "", r.get("hp_kind") or "нет"),
             ("версия пакета", "",r.get("xgboost") or r.get("lightgbm") or "нет")]
    rs = {"калибровка (КЛ)": src.rel(src.FIX[r["h"]]), **r.get("row_src", {})}  # КЛ — из манифеста FIX, не из метаданных ряда; прочие — если значение не из файла `meta` (R2, F2f, F3, cfg)
    return [{**base, "parameter": p, "original_range": a, "actual": b, **({"actual_source": rs[p]} if p in rs else {})} for p, a, b in items]
