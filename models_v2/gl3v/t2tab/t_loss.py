"""Таблица 2.8: целевая функция и метрика отбора бустингов — по тексту кода и метаданным рядов (раньше строка говорила «из умолчаний»).

Факты из кода берутся регулярным выражением по тексту (файлы закреплены sha в снимке); не нашлось — «нет источника: …», а не угаданное значение."""
from __future__ import annotations

import re

from . import src, t_fitcfg

STEPS2, CTX2, CORE3, C2CORE3, ENG3 = src.GL / "t2/steps.py", src.GL / "t2/ctx.py", src.GL / "t3/core.py", src.GL / "t3/c2core.py", src.GL / "t3/eng.py"
TARGET = {"abs": "ln RV_{t+h}", "rel": "ln RV_{t+h} − ln rv_m0", "avg": "ln среднего RV за [t+1, t+h]"}  # t2/spec.py, docstring Spec
SPLIT = {"p1": "блок года Y−1 (обучение t⁺ ≤ 31.12.(Y−2))", "p0": "блок года Y−1 (+ дообучение на t⁺ ≤ 31.12.(Y−1))", "diss": "год Y−1 (обучение t < Y−1)"}


def _find(path, pattern: str):
    m = re.search(pattern, path.read_text(encoding="utf-8"), re.M)
    return m.group(1) if m else None


def code_facts() -> dict:
    return {"xgb_patience": _find(STEPS2, r"^PATIENCE, CAP = (\d+),"),
            "xgb_eps": _find(CTX2, r'kind == "abs":\s*\n\s*t = np\.log\(self\.y \+ ([0-9e.\-]+)\)'),
            "lgb_patience": _find(CORE3, r"^PATIENCE = (\d+)"), "lgb_eps": _find(CORE3, r"^EPS = ([0-9e.\-]+)"),
            "lgb_qlike_eval": _find(C2CORE3, r'(eval_metric": eng\.qlike_eval)'), "lgb_min_fit_days": _find(ENG3, r"^MIN_FIT_DAYS = (\d+)")}


def _no(what: str, where: str) -> str:
    return f"нет источника: {what} (искали: {where})"


def _explicit(keys: list, default: str) -> str:
    return "заданы явно: " + ", ".join(keys) if keys else f"в параметрах не заданы ({default})"


def _lgb_loss_keys(r: dict, default) -> str:
    """Текст об objective и metric LightGBM — по параметрам, которые собирает код пути версии (`r['path_metric']`: `eng._params` / `params` пути), а не по json диссертации."""
    pm, keys = r["path_metric"], r.get("explicit_loss_keys", [])
    if pm["objective_set"] or any(k in keys for k in ("objective", "eval_metric")):
        raise SystemExit(f"t_loss: {r['series_id']}: objective/eval_metric заданы явно — текст ячейки не покрывает")
    d = f" ({default})" if default else ""
    if pm["metric"] is None:
        return f"objective и metric {_explicit(keys, default or 'умолчание LGBMRegressor')}"
    if pm["metric"] != "None" or keys:
        raise SystemExit(f"t_loss: {r['series_id']}: metric={pm['metric']!r}, явные ключи {keys} — текст ячейки не покрывает")
    return f"objective в параметрах не задан{d}; metric='None' (встроенная метрика отключена: spec.metric = {pm['spec_metric']}, t3/eng.py: _params)"


def _xgb_cfg(r: dict, f: dict) -> tuple:
    """Версия XGBoost с метаданными cfg: путь обучения и ранняя остановка — из кода (t_fitcfg.check), число деревьев — только ссылкой на поле cfg."""
    ft, keys = r["fit"], r.get("explicit_loss_keys", [])
    if "eval_metric" in keys or "objective" in keys:
        raise SystemExit(f"t_loss: {r['series_id']}: objective/eval_metric заданы явно — текст ячейки не покрывает")
    path = f"{ft['code']}, {ft['fn']}"
    obj = (f"квадратичная ошибка (reg:squarederror, умолчание XGBRegressor) по цели ln(RV + {f['xgb_eps']}); objective и eval_metric в параметрах (поле hp метаданных) не заданы; "
           f"путь обучения: {path} → t2/steps.py, make; цель — t2/ctx.py, target('abs')")
    if ft["no_es"]:
        met = (f"не применяется: ранней остановки нет — {path}: t2/steps.py, fit_n (fit без eval_set, early_stopping_rounds не задан); "
               f"число деревьев задано полем {ft['field']} метаданных ряда (в таблицу не переносится)")
    else:
        met = (f"RMSE (eval_metric не задан: умолчание reg:squarederror) на блоке ранней остановки — год A−1 (t⁺ ≤ 31.12.(A−1)), обучение t⁺ ≤ 31.12.(A−2) (A — год якоря); "
               f"patience {f['xgb_patience']} (t2/steps.py: PATIENCE; {path}: t2/steps.py, fit_es); число деревьев — best_iteration + 1, потолок — cfg.cap метаданных ряда")
    return obj, met


def xgb(r: dict, f: dict) -> tuple:
    """(целевая функция, метрика отбора) строки XGBoost."""
    if r.get("fit"):
        return _xgb_cfg(r, f)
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


# Путь обучения по ряду: (функции для проверки по тексту, подпись целевой функции, подпись метрики); нет ряда — общий путь t3/core.py::fit_step
FIT_PATH = {
    "T3S2.R2": ((("t3s2/fit.py", "fit_model"), ("t3/eng.py", "matrix"), ("t3/eng.py", "_params")),
                "t3s2/fit.py, fit_model; t3/eng.py, matrix и _params", "t3s2/fit.py, fit_model"),
    "T3c5.F2f": ((("t3/c2core.py", "fit_one"), ("t3/c2core.py", "matrix2")),
                 "t3/c2core.py, fit_one; matrix2", "t3/c2core.py, fit_one"),
    "T3c3.F3": ((("t3c3/fit.py", "fit_noes"), ("t3/c2core.py", "matrix2")),
                "t3c3/fit.py, fit_noes; t3/c2core.py, matrix2", "t3c3/fit.py, fit_noes: fit без eval_set"),
}


def _fit_sig(sid) -> tuple:
    """(подпись целевой функции, подпись метрики) исполняемого пути ряда; функции проверены по тексту файлов, нет — отказ."""
    if sid not in FIT_PATH:
        return "t3/core.py, fit_step", "t3/core.py, fit_step"
    funcs, so, sm = FIT_PATH[sid]
    for f, fn in funcs:
        if not re.search(rf"^def {fn}\(", (src.GL / f).read_text(encoding="utf-8"), re.M):
            raise SystemExit(f"t_loss.FIT_PATH[{sid}]: функции {fn} нет в {f}")
    return so, sm


def _noes_fit_text() -> str:
    """Текст `t3c3/fit.py::fit_noes` без комментариев; отказ, если в нём появились eval_set / early_stopping или n не из json диссертации."""
    full = (src.GL / "t3c3/fit.py").read_text(encoding="utf-8")
    m = re.search(r"^def fit_noes\(.*?(?=^def )", full, re.M | re.S)
    if not m:
        raise SystemExit("t_loss: fit_noes не найдена в t3c3/fit.py")
    body = re.sub(r"#.*", "", m.group(0))
    if "eval_set" in body or "early_stopping" in body or "callbacks" in body:
        raise SystemExit("t_loss: fit_noes использует eval_set/callbacks — текст ячейки F3 неверен")
    if not re.search(r'"ntrees": \[int\(core\.load_params\(H\)\["n_estimators"\]\)\]', full):
        raise SystemExit("t_loss: noes_spec в t3c3/fit.py больше не берёт n из params_h{H}.json")
    return body


def _lgb_noes(r: dict, f: dict) -> tuple:
    """Ступень NOES / F3 (t3c3): без eval_set, n = n_json (t3c3/fit.py: noes_spec, fit_noes); metric='None' (t3/eng.py: _params)."""
    _noes_fit_text()
    n = (r.get("ntrees") or [None])[0]
    so, sm = _fit_sig(r.get("series_id"))
    obj = (f"L2 (regression, объектив по умолчанию LGBMRegressor) по ln(RV + {f['lgb_eps']}); {_lgb_loss_keys(r, None)} ({so}; {r.get('loss_json')})")
    met = (f"не применяется: ранней остановки нет — {sm}; блок ES в обучение и остановку не входит (в метаданных шагов n_es_unused); "
           f"число деревьев не выбирается, а задано спецификацией: n = n_json = n_estimators из {r.get('loss_json')} ({n}; t3c3/fit.py: noes_spec), "
           f"меньше n — только если LightGBM прекращает рост сам (min_split_gain), patience {f['lgb_patience']} не используется")
    return obj, met


def _lgb_cfg(r: dict, f: dict) -> tuple:
    """Версия LightGBM с метаданными cfg (GF175, T400): без ранней остановки; путь функций и число деревьев — только ссылкой на поле cfg."""
    ft, sid = r["fit"], r["series_id"]
    if not ft["no_es"]:
        raise SystemExit(f"t_loss: {sid}: ранняя остановка есть — текст ячейки не покрывает")
    obj = (f"L2 (regression) по ln(RV + {f['lgb_eps']}); {_lgb_loss_keys(r, 'умолчание LGBMRegressor, объектив L2')} "
           f"({r['loss_json']}); путь: {t_fitcfg.chain_text(sid)}")
    met = (f"не применяется: ранней остановки нет — {ft['code']}, {ft['fn']}: fit без eval_set и callbacks"
           + ("" if sid.startswith("UPR8") else f" (upr10/gbm.py: ES[22] = False)") + f"; число деревьев задано полем {ft['field']} метаданных ряда (в таблицу не переносится)")
    return obj, met


def lgb(r: dict, f: dict) -> tuple:
    if r.get("fit"):
        return _lgb_cfg(r, f)
    sp = r.get("spec") or {}
    if not sp or not f["lgb_patience"] or not f["lgb_eps"]:
        return _no("метаданные ряда или код LightGBM", "t3/core.py, ряд *.s42.json"), _no("метрика ранней остановки", "t3/core.py, ряд *.s42.json")
    if r.get("series_id") == "T3c3.F3" and r.get("kind") == "NOES":
        return _lgb_noes(r, f)
    so, sm = _fit_sig(r.get("series_id"))
    obj = (f"L2 (regression) по ln(RV + {f['lgb_eps']}); {_lgb_loss_keys(r, 'умолчание LGBMRegressor')} ({so}; {r.get('loss_json')})")
    if sp.get("metric") == "qlike" and f["lgb_qlike_eval"]:
        met = f"QLIKE (пользовательская eval_metric eng.qlike_eval, {sm if r.get('series_id') in FIT_PATH else 't3/c2core.py, fit_one'}) на блоке ES (esy={sp.get('esy')}); patience {f['lgb_patience']}"
    elif sp.get("metric") == "qlike":
        met = _no("пользовательская метрика QLIKE в коде", "t3/c2core.py")
    else:
        met = f"l2 (умолчание) на блоке ES (esy={sp.get('esy')}); patience {f['lgb_patience']} ({sm})"
        if sp.get("esy") == 2 and sp.get("split") == "P" and f["lgb_min_fit_days"]:  # t3/eng.py: make_split — короткий fit даёт блок Y−1 (k=1)
            met = met.replace(f"(esy=2)", "(esy=2: блок Y−2…Y−1; если fit короче " + f["lgb_min_fit_days"] + " торговых дней — только Y−1, t3/eng.py: make_split)")

    if r.get("kind") == "NOES":
        met += "; kind=NOES (в метаданных: ES-блок шага не используется для обучения — поле n_es_unused); " + _no("прямое описание NOES", "ряд .s42.json, t3/c2core.py")
    return obj, met
