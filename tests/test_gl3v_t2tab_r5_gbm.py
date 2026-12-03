"""Р5-TAB2 / Л19-Т, таблица 2.8: целевая функция, метрика отбора и КЛ бустингов — из кода пути обучения и данных.

Оракул — AST файлов `models_v2/gl3v` (функции пути, ветка `fixed is None`, `ES[22]`, EPS, PATIENCE), прямое чтение json метаданных ряда и `FIX_h*.json`,
исполнение библиотек на крошечных данных; `t2tab` как источник ожиданий не используется. Мутанты — строки в памяти и подмена `_tree` (боевые файлы не пишутся)."""
from __future__ import annotations

import ast
import csv
import functools
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from models_v2.gl3v.t2tab import src, t_loss

G, FIXD = src.ROOT / "models_v2/gl3v", src.ROOT / "docs/otchety/gl3v/FIX"
TRAIN = {"T3S2.R2": ("t3s2/fit.py", "fit_model"), "T3c5.F2f": ("t3/c2core.py", "fit_one"), "T3c3.F3": ("t3c3/fit.py", "fit_noes")}
XGB = {"T2S5.S1": ("t2s5/calc.py", "fit_anchor"), "T2S2.D1": ("t2s2/calc.py", "fit_anchor"), "T2S4.Kc": ("t2s4/calc.py", "fit_anchor"),
       "UPR8.XG1.I120": ("upr8/gbm.py", "_fit"), "UPR8.XG5.I5": ("upr8/gbm.py", "_fit"), "UPR8.XG22.L6": ("upr8/gbm.py", "_fit")}
LGB = {"UPR8.LG5.GF175": ("upr8/gbm.py", "lgb_fit_model"), "UPR10.LG22.T400": ("upr10/gbm.py", "_train")}
BANNED = ("нет источника", "нет в метаданных", "нет файла", "нет данных", "значений HP в них нет")


def _tree(f: str):
    return ast.parse((G / f).read_text(encoding="utf-8"))


def _fn(f: str, n: str):
    return next((x for x in ast.walk(_tree(f)) if isinstance(x, ast.FunctionDef) and x.name == n), None)


def _cn(c) -> str:
    return c.func.attr if isinstance(c.func, ast.Attribute) else getattr(c.func, "id", "")


def _calls(fn, name: str) -> list:
    return [c for c in ast.walk(fn) if isinstance(c, ast.Call) and _cn(c) == name]


def _rows() -> list:
    with open(src.OUT / "2_8_gbm.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _row(sid: str, par: str, **ch) -> dict:
    return {**next(r for r in _rows() if r["series_id"] == sid and r["parameter"] == par), **ch}


def _rel(r) -> list:
    return [x.strip() for x in r["actual_source"].split(";")]


def _meta(r) -> dict:
    p = next((src.ROOT / x for x in _rel(r) if x.startswith("data/regen/") and x.endswith(".json")), None)
    return json.loads(p.read_text(encoding="utf-8")) if p is not None and p.exists() else {}


def _find(o, key):
    if isinstance(o, dict):
        return ([o[key]] if key in o else []) + [x for v in o.values() for x in _find(v, key)]
    return [x for v in o for x in _find(v, key)] if isinstance(o, list) else []


def _const(f: str, name: str):
    for n in ast.walk(_tree(f)):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name) and t.id == name and isinstance(n.value, ast.Constant):
                    return n.value.value
                if isinstance(t, ast.Tuple) and isinstance(n.value, ast.Tuple):
                    for a, b in zip(t.elts, n.value.elts):
                        if isinstance(a, ast.Name) and a.id == name and isinstance(b, ast.Constant):
                            return b.value
    return None


def _pairs(a: str) -> list:
    return re.findall(r"([\w/]+\.py), (\w+)", a)


def _xgb_eps():
    """EPS цели: `np.log(self.y + EPS)` в ветке kind == 'abs' функции target (t2/ctx.py)."""
    for n in ast.walk(_fn("t2/ctx.py", "target")):
        if isinstance(n, ast.If) and ast.unparse(n.test) == "kind == 'abs'":
            for c in (c for st in n.body for c in ast.walk(st) if isinstance(c, ast.Call) and _cn(c) == "log"):
                for a in c.args:
                    if isinstance(a, ast.BinOp) and isinstance(a.op, ast.Add) and ast.unparse(a.left) == "self.y" and isinstance(a.right, ast.Constant):
                        return a.right.value
    return None


@functools.lru_cache(maxsize=None)
def _default_eval_keys() -> tuple:
    from models_v2.gl3v.t2 import steps  # крошечные данные: какая метрика остановки у XGBRegressor без eval_metric
    X = np.random.default_rng(0).normal(size=(60, 3))
    m, _, _ = steps.fit_es(X, X[:, 0], np.arange(40), np.arange(40, 60), {}, 0, 5)
    return tuple(m.evals_result()["validation_0"])


@functools.lru_cache(maxsize=None)
def _default_objective() -> str:
    from models_v2.gl3v.t2 import steps
    return steps.make({}, 0, 1, False).get_params()["objective"]


def _xgb_obj_problem(r) -> str:
    a, sid = r["actual"], r["series_id"]
    xf, xn = XGB[sid]
    miss = [x for x in _rel(r) if not (src.ROOT / x).exists()]
    d, pr = _meta(r), _pairs(a.split("путь обучения:")[-1])
    if miss or not d:
        return f"названного файла нет {miss}"
    if any(_find(d, k) for k in ("objective", "eval_metric")):
        return "в метаданных ряда задан objective/eval_metric"
    base = ast.literal_eval(next(n.value for n in ast.walk(_tree("t2/steps.py")) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "BASE"))
    mk = _fn("t2/steps.py", "make")
    if {"objective", "eval_metric"} & (set(base) | {c.value for c in ast.walk(mk) if isinstance(c, ast.Constant) and isinstance(c.value, str)}):
        return "t2/steps.py: make или BASE задают objective/eval_metric"
    eps = _xgb_eps()
    if eps is None or not a.startswith("квадратичная ошибка (reg:squarederror") or "умолчание XGBRegressor" not in a or f"ln(RV + {eps!r})" not in a:
        return f"целевая функция не подтверждена (EPS={eps}): {a!r}"
    if _default_objective() != "reg:squarederror":
        return f"умолчание XGBRegressor: {_default_objective()}"
    if not any(c.args and ast.unparse(c.args[0]) == "'abs'" for c in _calls(_tree(xf), "target")):
        return f"{xf} не берёт цель ctx.target('abs')"
    want = [(xf, xn), ("t2/steps.py", "make"), ("t2/ctx.py", "target")]
    fn = _fn(xf, xn)
    if pr != want or fn is None or not ({"fit_es", "fit_n"} & {_cn(c) for c in ast.walk(fn) if isinstance(c, ast.Call)}):
        return f"путь в ячейке {pr} ≠ {want} или {xn} не вызывает fit_es/fit_n"
    if any(not _calls(_fn("t2/steps.py", w), "make") for w in ("fit_es", "fit_n")):
        return "fit_es/fit_n не вызывают make"
    return "" if all(f"models_v2/gl3v/{f}" in _rel(r) for f, _ in want) else "файл пути не назван в actual_source"


def _block_ok() -> bool:
    t = ast.unparse(_fn("t2/ctx.py", "block"))
    end = next((n for n in ast.walk(_tree("t2/ctx.py")) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "END"), None)
    return all(s in t for s in ("self.year == b", "np.datetime64(END(b))", "np.datetime64(END(b - 1))")) and end is not None and "12, 31" in ast.unparse(end)


def _xgb_met_problem(r) -> str:
    a, sid = r["actual"], r["series_id"]
    xf, xn = XGB[sid]
    d, fn = _meta(r), _fn(xf, xn)
    cfg = d.get("cfg") or {}
    if fn is None or "fixed" not in cfg or (xf, xn) not in _pairs(a) or f"models_v2/gl3v/{xf}" not in _rel(r) or "models_v2/gl3v/t2/steps.py" not in _rel(r):
        return "функция пути / cfg.fixed / названные файлы не найдены"
    iff = next((i for i in ast.walk(fn) if isinstance(i, ast.If) and ".fixed is None" in ast.unparse(i.test)), None)
    if iff is None:
        return f"{xn}: нет ветки `fixed is None`"
    inside = {id(x) for st in iff.body for x in ast.walk(st)}
    cin = {_cn(c) for c in ast.walk(fn) if isinstance(c, ast.Call) and id(c) in inside}
    cout = {_cn(c) for c in ast.walk(fn) if isinstance(c, ast.Call) and id(c) not in inside}
    mk, es, fixed = ast.unparse(_fn("t2/steps.py", "make")), _fn("t2/steps.py", "fit_es"), cfg["fixed"]
    if fixed is None:  # исполняется ветка ES: ячейка называет метрику, блок, patience из кода
        pat, fe = _const("t2/steps.py", "PATIENCE"), [c for c in _calls(fn, "fit_es")]
        ok = ("fit_es" in cin and "fit_n" not in cin and "es" in mk and f"kw['early_stopping_rounds'] = PATIENCE" in mk and isinstance(pat, int)
              and any(k.arg == "eval_set" for c in _calls(es, "fit") for k in c.keywords) and "int(m.best_iteration) + 1" in ast.unparse(es)
              and fe and any(ast.unparse(x).endswith(".cap") for x in fe[0].args) and "cap" in cfg
              and any(c.args and ast.unparse(c.args[0]) == "A - 1" for c in _calls(_tree(xf), "block")) and _block_ok())
        if not ok:
            return "код пути не подтверждает раннюю остановку (ветка fit_es, eval_set, PATIENCE, cap, блок A−1)"
        if _default_eval_keys() != ("rmse",) or _default_objective() != "reg:squarederror" or any(_find(d, k) for k in ("eval_metric",)):
            return f"метрика остановки по умолчанию {_default_eval_keys()}"
        want = ("RMSE (eval_metric не задан: умолчание reg:squarederror)", "год A−1", "t⁺ ≤ 31.12.(A−2)", "best_iteration + 1", "cfg.cap")
        if [s for s in want if s not in a] or re.findall(r"patience (\d+)", a) != [str(pat)]:
            return f"ячейка ≠ коду (patience {pat}, RMSE, блок A−1): {a!r}"
        return ""
    ok = "fit_n" in cout and "fit_es" not in cout and not any(k.arg == "eval_set" for c in _calls(_fn("t2/steps.py", "fit_n"), "fit") for k in c.keywords)
    ok = ok and _calls(_fn("t2/steps.py", "fit_n"), "make") and ast.unparse(_calls(_fn("t2/steps.py", "fit_n"), "make")[0].args[-1]) == "False" and "if es:" in mk
    if not ok:
        return "код пути: ранняя остановка есть (или fit_n не без eval_set)"
    if not a.startswith("не применяется") or "cfg.fixed" not in a or re.search(r"rmse|patience", a, re.I) or re.search(rf"(?<![\w.]){fixed}(?![\w.])", a):
        return f"ранней остановки нет (cfg.fixed = {fixed}), а ячейка её утверждает или переносит число: {a!r}"
    return ""


def _lgb_chain_problem(r) -> str:
    sid, a = r["series_id"], r["actual"]
    miss = [x for x in _rel(r) if not (src.ROOT / x).exists()]
    pj = [src.ROOT / x for x in _rel(r) if "params_h" in x]
    if miss or not _meta(r) or len(pj) != 1:
        return f"названные файлы: нет {miss}, params-файл {pj}"
    if any(_find(json.loads(pj[0].read_text()), k) for k in ("objective", "metric", "eval_metric")):
        return "в params-файле заданы objective/metric"
    if "путь:" not in a or "; цель — " not in a:
        return "в ячейке нет пути обучения и цели"
    ch, tg = a.split("путь:")[-1].split("; цель — ")
    chain, target = _pairs(ch), _pairs(tg)
    if not chain or chain[0] != LGB[sid] or len(target) != 1 or chain[-1] != ("t3/core.py", "make_params"):
        return f"цепочка {chain} / цель {target}"
    for f, n in (*chain, *target):
        if f"models_v2/gl3v/{f}" not in _rel(r) or _fn(f, n) is None:
            return f"{f}::{n}: файл не назван или функции нет"
    for (f1, n1), (f2, n2) in zip(chain, chain[1:]):  # n1 вызывает n2 — либо оба вызваны одним вызывающим (данные идут через переменную)
        both = any(n2 in {_cn(c) for c in ast.walk(x) if isinstance(c, ast.Call)} and n1 in {_cn(c) for c in ast.walk(x) if isinstance(c, ast.Call)}
                   for x in ast.walk(_tree(f1)) if isinstance(x, ast.FunctionDef))
        if n2 not in {_cn(c) for c in ast.walk(_fn(f1, n1)) if isinstance(c, ast.Call)} and not both:
            return f"{n1} не ведёт к {n2}"
    mp = _fn("t3/core.py", "make_params")
    if "objective" in {c.value for c in ast.walk(mp) if isinstance(c, ast.Constant)} | {k.arg for c in ast.walk(mp) if isinstance(c, ast.Call) for k in c.keywords}:
        return "make_params задаёт objective"
    eps = _const("t3/core.py", "EPS")
    lg = [x for x in _calls(_fn(*target[0]), "log") for y in x.args if isinstance(y, ast.BinOp) and any(isinstance(z, ast.Name) and z.id == "EPS" for z in ast.walk(y))]
    return "" if lg and a.startswith("L2 (regression) по ln(RV + " + repr(eps) + ")") else f"цель: np.log(… + EPS) в {target} / EPS={eps} / текст: {a[:60]!r}"


def _lgb_params_actual(sid: str) -> dict:
    if sid == "UPR10.LG22.T400":
        from models_v2.gl3v.upr10 import gbm
        return gbm.params(gbm.spec_of(22, "dev"), gbm.LCfg(22, (42,)), 42, 2019)
    from models_v2.gl3v.upr8 import gbm
    return gbm.lgb_params(gbm.S2.spec_of(gbm.f3.STATE)[0], 42, 2019, 175, SimpleNamespace(leaves=None))


def _lgb_metric_claim_problem(r) -> str:
    p, a = _lgb_params_actual(r["series_id"]), r["actual"]
    if "objective" in p:
        return "в параметрах кода задан objective"
    m = p.get("metric")
    return "" if (m is None and "metric в параметрах не заданы" in a) or (m is not None and f"metric='{m}'" in a) else f"код задаёт metric={m!r}, ячейка: {a[:110]!r}"


def _lgb_met_problem(r) -> str:
    sid, a = r["series_id"], r["actual"]
    cfg, fn = _meta(r).get("cfg") or {}, _fn(*LGB[sid])
    if fn is None or LGB[sid] not in _pairs(a) or f"models_v2/gl3v/{LGB[sid][0]}" not in _rel(r):
        return "функция обучения не найдена / не названа"
    fits = _calls(fn, "fit")
    if sid == "UPR8.LG5.GF175":
        no_es, field = not _calls(fn, "early_stopping") and fits and not any(k.arg in ("eval_set", "callbacks") for c in fits for k in c.keywords), "cfg.n"
        no_es = no_es and cfg.get("train") == "fit" and isinstance(cfg.get("n"), int)
    else:
        from models_v2.gl3v.upr10 import gbm
        es = ast.literal_eval(next(n.value for n in ast.walk(_tree("upr10/gbm.py")) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "ES"))
        iff = next((i for i in ast.walk(fn) if isinstance(i, ast.If) and ast.unparse(i.test) == "ES[h]"), None)
        no_es = (es[22] is False and gbm.ES[22] is False and iff is not None and any(k.arg == "eval_set" for st in iff.body for c in ast.walk(st) if isinstance(c, ast.Call) for k in c.keywords)
                 and isinstance(cfg.get("trees"), int) and "ES[22] = False" in a)
        field = "cfg.trees"
    if not no_es:
        return "код пути: ранняя остановка есть или поле числа деревьев не найдено"
    n = cfg.get("n") or cfg.get("trees")
    if not a.startswith("не применяется") or field not in a or re.search(r"rmse|l2|qlike|patience|на блоке es", a, re.I) or re.search(rf"(?<![\w.]){n}(?![\w.])", a):
        return f"ранней остановки нет, а ячейка её утверждает / переносит число деревьев: {a!r}"
    return ""


def _kl_problem(r) -> str:
    named = [src.ROOT / x for x in _rel(r)]
    if [p for p in named if not p.exists()] or [p.name for p in named] != [f"FIX_h{r['h']}.json"]:
        return f"источник КЛ {_rel(r)} ≠ FIX_h{r['h']}.json"
    got = [v["kl"] for v in (json.loads(named[0].read_text()).get("versions") or []) if v.get("series_id") == r["series_id"]]
    return "" if got == [r["actual"]] else f"КЛ в ячейке {r['actual']!r}, в манифесте {got}"


def test_known_answer_code_facts():
    f = t_loss.code_facts()
    assert f["xgb_patience"] == "50" and f["lgb_patience"] == "50" and f["xgb_eps"] == "1e-10" and f["lgb_eps"] == "1e-10" and f["lgb_qlike_eval"]


def test_xgb_text_on_synthetic_row_and_explicit_keys():
    f = {"xgb_patience": "50", "xgb_eps": "1e-10"}
    r = {"spec": {"target": "abs", "level": "S0", "split": "p1"}}
    obj, met = t_loss.xgb(r, f)
    assert "reg:squarederror" in obj and "ln RV_{t+h}" in obj and "не заданы" in obj and "patience 50" in met and "RMSE" in met
    obj2, _ = t_loss.xgb({**r, "explicit_loss_keys": ["objective"]}, f)
    assert "заданы явно: objective" in obj2


def test_real_rows_cover_every_boosting_row_without_default_wording():
    rows = [r for r in _rows() if r["parameter"] in ("целевая функция", "метрика отбора")]
    assert len(rows) == len([r for r in _rows() if r["parameter"] == "learning_rate"]) * 2 == 22
    assert not [r for r in rows if "извлечь из метаданных рядов не удалось" in r["actual"] or "в json не задана" in r["actual"]]
    assert not [r for r in rows if any(b in c for c in r.values() for b in BANNED)]  # «нет источника» и подобных утверждений в таблице нет
    x = {r["series_id"]: r["actual"] for r in rows if r["model"] == "XGBoost" and r["parameter"] == "метрика отбора"}
    assert set(x) == set(XGB) and all(a.startswith("не применяется") if _meta(_row(s, "метрика отбора"))["cfg"]["fixed"] is not None else ("patience 50" in a and "RMSE" in a) for s, a in x.items())
    lg = [r for r in rows if r["model"] == "LightGBM" and r["parameter"] == "метрика отбора"]
    assert {r["series_id"] for r in lg} == set(TRAIN) | set(LGB)
    for r in lg:  # по существу: что утверждает ячейка — решает код пути обучения версии (AST), а не слова «QLIKE»/«NOES»
        a = r["actual"]
        if r["series_id"] in LGB:
            assert a.startswith("не применяется"), a  # без eval_set / ES[22] = False — подробности в test_lgb_*
            continue
        fn = _fn(*TRAIN[r["series_id"]])
        assert fn is not None, r["series_id"]
        kw = {k.arg for c in _calls(fn, "fit") for k in c.keywords}
        if "eval_set" in kw or _calls(fn, "early_stopping"):  # остановка есть: ячейка называет метрику и patience
            assert re.match(r"\w+ \(умолчание\) на блоке ES \(esy=\d", a) and re.search(r"patience \d+(?! не используется)", a), a
        else:  # остановки нет: метрику остановки ячейка не утверждает, источник числа деревьев — params-файл
            n = json.loads((src.ROOT / "moex_volatility/models/lightgbm/params_h22.json").read_text(encoding="utf-8"))["n_estimators"]
            m = re.search(r"n_estimators из [\w/.]*params_h22\.json \((\d+);", a)
            assert a.startswith("не применяется") and "qlike" not in a.lower() and "на блоке ES" not in a and m and int(m[1]) == n, a


def test_mutation_code_changed_gives_no_source_not_a_guess(tmp_path, monkeypatch):
    p = tmp_path / "steps.py"
    p.write_text("# PATIENCE убран\n", encoding="utf-8")
    monkeypatch.setattr(t_loss, "STEPS2", p)
    assert t_loss.code_facts()["xgb_patience"] is None
    obj, met = t_loss.xgb({"spec": {"target": "abs"}}, t_loss.code_facts())
    assert obj.startswith("нет источника") and met.startswith("нет источника")


# ---- Л19-Т (3): путь обучения всех 11 версий — по коду и данным
@pytest.mark.parametrize("sid", sorted(XGB))
def test_xgb_objective_and_metric_cells_confirmed_by_code_and_data(sid):
    assert _xgb_obj_problem(_row(sid, "целевая функция")) == ""
    assert _xgb_met_problem(_row(sid, "метрика отбора")) == ""


def test_xgb_es_split_matches_cfg_fixed_known_answer():  # оракул не пуст: ES у D1, I5, Kc, L6; фиксированное число деревьев у S1, I120 (cfg.fixed — число)
    fx = {s: _meta(_row(s, "метрика отбора"))["cfg"]["fixed"] for s in XGB}
    assert {s for s, v in fx.items() if v is None} == {"T2S2.D1", "T2S4.Kc", "UPR8.XG5.I5", "UPR8.XG22.L6"} and fx["T2S5.S1"] == fx["UPR8.XG1.I120"] == 120
    assert _default_eval_keys() == ("rmse",) and _default_objective() == "reg:squarederror" and _const("t2/steps.py", "PATIENCE") == 50 and _xgb_eps() == 1e-10


@pytest.mark.parametrize("sid", sorted(LGB))
def test_lgb_objective_chain_and_metric_cells_confirmed_by_code_and_data(sid):
    assert _lgb_chain_problem(_row(sid, "целевая функция")) == ""
    assert _lgb_met_problem(_row(sid, "метрика отбора")) == ""


@pytest.mark.parametrize("sid", [
    "UPR8.LG5.GF175",
    pytest.param("UPR10.LG22.T400", marks=pytest.mark.xfail(strict=True, reason=(
        "РАСХОЖДЕНИЕ: ячейка T400 «objective и metric в параметрах не заданы», а upr10/gbm.params → t3/eng._params при spec.metric = qlike (noes_spec) "
        "задаёт metric='None' (как у F3, где ячейка это говорит); objective не задан — верно"))),
])
def test_lgb_cell_metric_claim_equals_params_built_by_code(sid):
    assert _lgb_metric_claim_problem(_row(sid, "целевая функция")) == ""


@pytest.mark.parametrize("sid", sorted({r["series_id"] for r in _rows()}))
def test_calibration_equals_fix_manifest_for_every_version(sid):
    r = [r for r in _rows() if r["series_id"] == sid and r["parameter"] == "калибровка (КЛ)"]
    assert len(r) == 1 and _kl_problem(r[0]) == ""


def test_eleven_versions_and_known_calibration():
    kl = {r["series_id"]: r["actual"] for r in _rows() if r["parameter"] == "калибровка (КЛ)"}
    assert len(kl) == 11 and kl["T3S2.R2"] == "KL1" and kl["T2S4.Kc"] == "KL0" and set(kl) >= set(XGB) | set(LGB) | set(TRAIN)


# ---- Л19-Т (7): мутанты (строки в памяти; код — подмена `_tree`)
def _mut_code(monkeypatch, f, old, new):
    text = (G / f).read_text(encoding="utf-8")
    assert old in text, (f, old)
    real, tree = _tree, ast.parse(text.replace(old, new, 1))
    monkeypatch.setattr(__import__(__name__, fromlist=["x"]), "_tree", lambda x: tree if x == f else real(x))


def test_mutant_xgb_no_source_returned_caught():
    for sid in XGB:
        for par, fn in (("целевая функция", _xgb_obj_problem), ("метрика отбора", _xgb_met_problem)):
            bad = _row(sid, par, actual="нет источника: метаданные ряда или код XGBoost (искали: t2/steps.py, t2/ctx.py)")
            assert fn(bad), (sid, par)
            assert any(b in c for c in bad.values() for b in BANNED)  # и общий оракул фраз


def test_mutant_s1_and_i120_metric_with_rmse_patience_50_caught():
    es_text = _row("T2S2.D1", "метрика отбора")["actual"]
    for sid in ("T2S5.S1", "UPR8.XG1.I120"):
        assert _xgb_met_problem(_row(sid, "метрика отбора")) == "" and _xgb_met_problem(_row(sid, "метрика отбора", actual=es_text))


def test_mutant_d1_i5_kc_l6_not_applicable_caught():
    na = _row("T2S5.S1", "метрика отбора")["actual"]
    for sid in ("T2S2.D1", "UPR8.XG5.I5", "T2S4.Kc", "UPR8.XG22.L6"):
        assert _xgb_met_problem(_row(sid, "метрика отбора", actual=na)), sid
        assert _xgb_met_problem(_row(sid, "метрика отбора", actual=_row(sid, "метрика отбора")["actual"].replace("patience 50", "patience 40"))), sid
        assert _xgb_met_problem(_row(sid, "метрика отбора", actual=_row(sid, "метрика отбора")["actual"].replace("год A−1", "год A−2"))), sid


def test_mutant_gf175_and_t400_metric_with_early_stopping_caught():
    es = "l2 (умолчание) на блоке ES (esy=1); patience 50 (upr8/gbm.py, lgb_fit_model)"
    for sid in LGB:
        assert _lgb_met_problem(_row(sid, "метрика отбора", actual=es)), sid
        assert _lgb_met_problem(_row(sid, "метрика отбора", actual=_row(sid, "метрика отбора")["actual"] + "; число деревьев 175 / 400"))
        assert _lgb_chain_problem(_row(sid, "целевая функция", actual="нет источника: метаданные ряда или код LightGBM (искали: t3/core.py)"))


def test_mutant_lgb_chain_label_broken_caught():
    for sid in LGB:
        a = _row(sid, "целевая функция")["actual"]
        assert _lgb_chain_problem(_row(sid, "целевая функция", actual=a.replace("make_params", "make_paramz")))  # функции нет
        assert _lgb_chain_problem(_row(sid, "целевая функция", actual=a.replace("t3/eng.py, _params →", "t3/core.py, load_params →")))  # звено не вызывает следующее


def test_mutant_code_with_early_stopping_in_gf175_and_es22_true_caught(monkeypatch):
    _mut_code(monkeypatch, "upr8/gbm.py", ".fit(X[fit][:, cols], y[fit])", ".fit(X[fit][:, cols], y[fit], eval_set=[(X[es], y[es])])")
    assert _lgb_met_problem(_row("UPR8.LG5.GF175", "метрика отбора"))


def test_mutant_code_es22_true_in_t400_caught(monkeypatch):
    _mut_code(monkeypatch, "upr10/gbm.py", "ES = {1: True, 22: False}", "ES = {1: True, 22: True}")
    assert _lgb_met_problem(_row("UPR10.LG22.T400", "метрика отбора"))


@pytest.mark.parametrize("f,old,new", [
    ("t2/steps.py", 'BASE = {"tree_method": "hist",', 'BASE = {"objective": "reg:gamma", "tree_method": "hist",'),
    ("t2/steps.py", "m.fit(X[tr], y[tr], verbose=False)", "m.fit(X[tr], y[tr], eval_set=[(X[tr], y[tr])], verbose=False)"),
    ("t2/steps.py", "PATIENCE, CAP = 50, 1000", "PATIENCE, CAP = 40, 1000"),
    ("t2/ctx.py", "t = np.log(self.y + 1e-10)\n            elif kind == \"avg\"", "t = np.log(self.y + 1e-8)\n            elif kind == \"avg\""),
])
def test_mutant_xgb_code_caught(monkeypatch, f, old, new):
    _mut_code(monkeypatch, f, old, new)
    assert any(fn(_row(s, p)) for s in XGB for p, fn in (("целевая функция", _xgb_obj_problem), ("метрика отбора", _xgb_met_problem)))


def test_mutant_eps_in_cell_caught():
    assert _xgb_obj_problem(_row("T2S2.D1", "целевая функция", actual=_row("T2S2.D1", "целевая функция")["actual"].replace("1e-10", "1e-8")))
    assert _lgb_chain_problem(_row("UPR8.LG5.GF175", "целевая функция", actual=_row("UPR8.LG5.GF175", "целевая функция")["actual"].replace("1e-10", "1e-8")))


def test_mutant_calibration_substituted_and_source_without_calibration_caught():
    for sid in sorted({r["series_id"] for r in _rows()}):
        r = next(r for r in _rows() if r["series_id"] == sid and r["parameter"] == "калибровка (КЛ)")
        assert _kl_problem({**r, "actual": "KL0" if r["actual"] == "KL1" else "KL1"}), sid
        meta = next(x for x in _rel(_row(sid, "происхождение значений параметров")) + _rel(_row(sid, "число признаков")) if x.endswith(".json") and "FIX_h" not in x)
        assert _kl_problem({**r, "actual_source": meta}), sid  # файл без КЛ
        assert _kl_problem({**r, "actual_source": "docs/otchety/gl3v/FIX/FIX_h%d.json" % (22 if r["h"] != "22" else 5)}), sid
