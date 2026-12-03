"""Таблица 2.8: путь обучения версий, у которых в метаданных только `cfg` (XGBoost T2S5.S1, T2S2.D1, T2S4.Kc, UPR8.XG*; LightGBM UPR8.LG5.GF175, UPR10.LG22.T400),
и происхождение HP шагов F2f. Функции и строки кода проверяются по тексту файлов; не нашлись — отказ сборки, а не угаданная подпись."""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import src

STEPS, CTX = "t2/steps.py", "t2/ctx.py"
XGB_CODE = {"T2S5.S1": ("t2s5/calc.py", "fit_anchor"), "T2S2.D1": ("t2s2/calc.py", "fit_anchor"), "T2S4.Kc": ("t2s4/calc.py", "fit_anchor")}
XGB_UPR8 = ("upr8/gbm.py", "_fit")  # UPR8.XG*: fit_anchor → _fit
LGB_CODE = {"UPR8.LG5.GF175": ("upr8/gbm.py", "lgb_fit_model"), "UPR10.LG22.T400": ("upr10/gbm.py", "_train")}
LGB_CHAIN = {"UPR8.LG5.GF175": ((("upr8/gbm.py", "lgb_fit_model"), ("upr8/gbm.py", "lgb_params"), ("t3s4/fit.py", "params"), ("t3/eng.py", "_params"), ("t3/core.py", "make_params")),
                                ("t3/eng.py", "matrix")),
             "UPR10.LG22.T400": ((("upr10/gbm.py", "_train"), ("upr10/gbm.py", "params"), ("t3/eng.py", "_params"), ("t3/core.py", "make_params")), ("t3/c2core.py", "matrix2"))}
LGB_CALLER = {"UPR10.LG22.T400": ("upr10/gbm.py", "fit_year")}  # `_train` и `params` вызываются из fit_year, а не одна другой
CH1 = src.G / "T3/C2/chain_h1.json"
S4A = "T3/C1/S4_h1_S4a_Y{y}.json"
RG4_TEXT = ('"num_leaves": max(4, int(round(int(p["num_leaves"]) / 2)))', '"min_child_samples": int(p["min_child_samples"]) * 2', '"learning_rate": float(p["learning_rate"]) * 0.5')


def _text(f: str) -> str:
    return (src.GL / f).read_text(encoding="utf-8")


def _body(f: str, fn: str) -> str:
    """Текст функции `fn` файла `f` без комментариев; нет функции — отказ."""
    m = re.search(rf"^(?:    )?def {fn}\(.*?(?=^(?:    )?def |^class |\Z)", _text(f), re.M | re.S)
    if not m:
        raise SystemExit(f"t_fitcfg: функции {fn} нет в {f}")
    return re.sub(r"#.*", "", m.group(0))


def code_of(sid: str, model: str) -> tuple:
    return XGB_CODE.get(sid, XGB_UPR8) if model == "XGBoost" else LGB_CODE[sid]


def chain_text(sid: str) -> str:
    """Цепочка функций пути LightGBM (каждая проверена по тексту) и функция цели. Если первые две функции вызываются из одной (T400: `fit_year`),
    подпись говорит это, а не «_train → params»."""
    chain, tgt = LGB_CHAIN[sid]
    for f, fn in (*chain, tgt):
        _body(f, fn)
    if sid in LGB_CALLER:
        cf, cn = LGB_CALLER[sid]
        calls = {m.group(1) for m in re.finditer(r"(\w+)\(", _body(cf, cn))}
        (f1, n1), (f2, n2) = chain[:2]
        if cf != f1 or f1 != f2 or not {n1, n2} <= calls:
            raise SystemExit(f"t_fitcfg: {cf}::{cn} не вызывает {n1} и {n2} — подпись пути {sid} неверна")
        head = f"{cf}: {cn} вызывает {f1}, {n1} и {f2}, {n2}; {n2} → "
        return head + " → ".join(f"{f}, {fn}" for f, fn in chain[2:]) + f"; цель — {tgt[0]}, {tgt[1]}"
    return " → ".join(f"{f}, {fn}" for f, fn in chain) + f"; цель — {tgt[0]}, {tgt[1]}"


def path_metric(sid: str, cfg: dict) -> dict:
    """Параметры, которые на самом деле собирает код пути версии (без обучения): metric / objective в них и spec.metric."""
    if sid.startswith("UPR10"):
        from models_v2.gl3v.upr10 import gbm
        sp = gbm.spec_of(22, "dev")
        p = gbm.params(sp, gbm.LCfg(22, (42,)), 42, 2019)
    else:
        from types import SimpleNamespace

        from models_v2.gl3v.upr8 import gbm
        sp = gbm.S2.spec_of(gbm.f3.STATE)[0]
        p = gbm.lgb_params(sp, 42, 2019, cfg["n"], SimpleNamespace(leaves=None))
    return {"metric": p.get("metric"), "objective_set": "objective" in p, "spec_metric": sp.get("metric")}


def check(sid: str, model: str, no_es: bool) -> None:
    """Отказ, если код пути не такой, как утверждает ячейка: вызов fit_n / fit_es, цель ln, отсутствие eval_set."""
    f, fn = code_of(sid, model)
    body = _body(f, fn)
    if model == "XGBoost":
        for w in ("make", "fit_n", "fit_es"):
            _body(STEPS, w)
        use = "steps.fit_n(" if no_es else "steps.fit_es("
        if use not in body:
            raise SystemExit(f"t_fitcfg: {f} не вызывает нужный путь обучения — текст ячейки {sid} неверен")
        if 'ctx.target("abs")' not in _text(f):
            raise SystemExit(f"t_fitcfg: {f} не берёт цель ctx.target('abs')")
    elif sid.startswith("UPR8") and re.search(r"eval_set|early_stopping|callbacks", body):
        raise SystemExit(f"t_fitcfg: {f}::{fn} использует eval_set/callbacks — текст ячейки {sid} неверен")
    elif sid.startswith("UPR10") and not re.search(r"if ES\[h\]:.*eval_set", body, re.S):
        raise SystemExit(f"t_fitcfg: {f}::{fn}: eval_set не под условием ES[h]")
    if model == "LightGBM":
        chain_text(sid)


def cfg_extra(out: dict, d: dict, cfg: dict, sid: str, h: int, meta: str) -> dict:
    """Поля версии с метаданными `cfg`: ранняя остановка (по cfg и коду), поле числа деревьев, явные objective/metric, источники ячеек."""
    if out["model"] == "XGBoost":
        no_es, field, lj = cfg.get("fixed") is not None, "cfg.fixed", None
        ex = {"explicit_loss_keys": [k for k in ("objective", "eval_metric") if k in (d.get("hp") or {})]}
    else:
        p = src.ROOT / f"moex_volatility/models/lightgbm/params_h{h}.json"
        lj = src.rel(p)
        ex = {"loss_json": lj, "explicit_loss_keys": [k for k in ("objective", "eval_metric", "metric") if k in json.loads(p.read_text())],
              "path_metric": path_metric(sid, cfg)}
        if sid.startswith("UPR10"):
            no_es, field = not src.literal(src.GL / "upr10/gbm.py", "ES")[h], "cfg.trees"
        else:
            no_es, field = cfg.get("train") == "fit" and cfg.get("n") is not None, "cfg.n"
    check(sid, out["model"], no_es)
    f, fn = code_of(sid, out["model"])
    return {**ex, "fit": {"no_es": no_es, "field": field, "code": f, "fn": fn}, "row_src": row_src(sid, out["model"], meta, lj)}


def row_src(sid: str, model: str, meta: str, lj) -> dict:
    """Файлы, из которых воспроизводятся ячейки «целевая функция» и «метрика отбора»: метаданные ряда и код пути."""
    f, _ = code_of(sid, model)
    g = lambda *fs: "; ".join((meta, *(f"models_v2/gl3v/{x}" for x in fs)))  # noqa: E731
    if model == "XGBoost":
        return {"целевая функция": g(f, STEPS, CTX), "метрика отбора": g(f, STEPS)}
    chain, tgt = LGB_CHAIN[sid]
    return {"целевая функция": "; ".join((meta, lj, *(f"models_v2/gl3v/{x}" for x in dict.fromkeys(c[0] for c in (*chain, tgt))))), "метрика отбора": g(f)}


def _rg4(w: dict, k: str):
    return {"num_leaves": max(4, int(round(w["num_leaves"] / 2))), "min_child_samples": w["min_child_samples"] * 2, "learning_rate": w["learning_rate"] * 0.5}.get(k)


def f2f_origin(by: dict, keys: tuple) -> tuple:
    """Происхождение HP шагов 2018–2021 ряда F2f: «s4a» — значение = winner S4a этого года; «rg4» — winner, пересчитанный RG4 (t3/c2core.py: RG).
    Возвращает (происхождение по ключам, {ключ: файлы данных}); не установлено — отказ."""
    if not all(x in _text("t3/c2core.py") for x in RG4_TEXT):
        raise SystemExit("t_fitcfg: формула RG4 в t3/c2core.py изменилась")
    ch = json.loads(CH1.read_text())["spec"]["hp_by_year"]
    paths = {y: src.G / S4A.format(y=y) for y in range(2018, 2022)}
    win = {y: json.loads(Path(p).read_text())["winner"] for y, p in paths.items()}
    org, files = {}, {}
    for k in keys:
        kinds = set()
        for y, w in win.items():
            v = by[str(y)][k]
            if v != ch[str(y)][k]:
                raise SystemExit(f"t_fitcfg: F2f {k} {y}: метаданные ≠ chain_h1.json")
            kinds.add("s4a" if v == w[k] else "rg4" if _rg4(w, k) == v else None)
        if len(kinds) != 1 or None in kinds:
            raise SystemExit(f"t_fitcfg: F2f {k}: происхождение не установлено ({kinds})")
        org[k] = kinds.pop()
        files[k] = [*(src.rel(p) for p in paths.values()), *([src.rel(CH1)] if org[k] == "rg4" else [])]
    return org, files
