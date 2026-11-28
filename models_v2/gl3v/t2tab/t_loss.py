"""Таблица 2.8: целевая функция и метрика отбора бустингов — по тексту кода и метаданным рядов (раньше строка говорила «из умолчаний»).

Факты из кода берутся регулярным выражением по тексту (файлы закреплены sha в снимке); не нашлось — «нет источника: …», а не угаданное значение."""
from __future__ import annotations

import re

from . import src

STEPS2, CTX2, CORE3, C2CORE3 = src.GL / "t2/steps.py", src.GL / "t2/ctx.py", src.GL / "t3/core.py", src.GL / "t3/c2core.py"
TARGET = {"abs": "ln RV_{t+h}", "rel": "ln RV_{t+h} − ln rv_m0", "avg": "ln среднего RV за [t+1, t+h]"}  # t2/spec.py, docstring Spec
SPLIT = {"p1": "блок года Y−1 (обучение t⁺ ≤ 31.12.(Y−2))", "p0": "блок года Y−1 (+ дообучение на t⁺ ≤ 31.12.(Y−1))", "diss": "год Y−1 (обучение t < Y−1)"}


def _find(path, pattern: str):
    m = re.search(pattern, path.read_text(encoding="utf-8"), re.M)
    return m.group(1) if m else None


def code_facts() -> dict:
    return {"xgb_patience": _find(STEPS2, r"^PATIENCE, CAP = (\d+),"),
            "xgb_eps": _find(CTX2, r'kind == "abs":\s*\n\s*t = np\.log\(self\.y \+ ([0-9e.\-]+)\)'),
            "lgb_patience": _find(CORE3, r"^PATIENCE = (\d+)"), "lgb_eps": _find(CORE3, r"^EPS = ([0-9e.\-]+)"),
            "lgb_qlike_eval": _find(C2CORE3, r'(eval_metric": eng\.qlike_eval)')}


def _no(what: str, where: str) -> str:
    return f"нет источника: {what} (искали: {where})"


def _explicit(keys: list, default: str) -> str:
    return "заданы явно: " + ", ".join(keys) if keys else f"в параметрах не заданы ({default})"


def xgb(r: dict, f: dict) -> tuple:
    """(целевая функция, метрика отбора) строки XGBoost."""
    sp = r.get("spec") or {}
    if not sp or not f["xgb_patience"] or not f["xgb_eps"]:
        return _no("метаданные ряда или код XGBoost", "t2/steps.py, t2/ctx.py, ряд *_meta.json"), _no("метрика ранней остановки", "t2/steps.py, ряд *_meta.json")
    keys = r.get("explicit_loss_keys", [])
    tgt = TARGET.get(sp.get("target"), f"target={sp.get('target')}")
    obj = (f"квадратичная ошибка (reg:squarederror) по цели {tgt} (ln(RV + {f['xgb_eps']}), t2/ctx.py:target); "
           f"objective и eval_metric {_explicit(keys, 'умолчание XGBRegressor')}; level={sp.get('level')}")
    met = (f"RMSE (умолчание eval_metric для reg:squarederror) на блоке ранней остановки: {SPLIT.get(sp.get('split'), 'split=' + str(sp.get('split')))}; "
           f"patience {f['xgb_patience']} (t2/steps.py)")
    return obj, met


def lgb(r: dict, f: dict) -> tuple:
    sp = r.get("spec") or {}
    if not sp or not f["lgb_patience"] or not f["lgb_eps"]:
        return _no("метаданные ряда или код LightGBM", "t3/core.py, ряд *.s42.json"), _no("метрика ранней остановки", "t3/core.py, ряд *.s42.json")
    keys = r.get("explicit_loss_keys", [])
    obj = (f"L2 (regression) по ln(RV + {f['lgb_eps']}); objective и metric {_explicit(keys, 'умолчание LGBMRegressor')} (t3/core.py, fit_step; {r.get('loss_json')})")
    if sp.get("metric") == "qlike" and f["lgb_qlike_eval"]:
        met = f"QLIKE (пользовательская eval_metric eng.qlike_eval, t3/c2core.py, fit_one) на блоке ES (esy={sp.get('esy')}); patience {f['lgb_patience']}"
    elif sp.get("metric") == "qlike":
        met = _no("пользовательская метрика QLIKE в коде", "t3/c2core.py")
    else:
        met = f"l2 (умолчание) на блоке ES (esy={sp.get('esy')}); patience {f['lgb_patience']} (t3/core.py, fit_step)"
    if r.get("kind") == "NOES":
        met += "; kind=NOES (в метаданных: ES-блок шага не используется для обучения — поле n_es_unused); " + _no("прямое описание NOES", "ряд .s42.json, t3/c2core.py")
    return obj, met
