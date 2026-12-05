"""Обучение шагов листа: GF175 с новыми параметрами LightGBM (линейные листья, случайность в дереве) и контроли «чужая бумага»; без правки закрытых пакетов.

Шаг = (конфигурация, зерно, якорь): модель якоря и прогноз строк его годов. Настройки — `lgbm_h5c.fit.params` (GF175: 175 деревьев × 8 листьев, потоков 2) + `cfg.extra`; строки обучения — как у базы
(`lgbm_h5c.fit.fit_rows`, без исключения IRAO). Без новых параметров и без контроля шаг = вызов `lgb.LGBMRegressor(**params).fit(X[fit], y[fit])` — GF175 побитно (проверка `--known`).
Контроль N: входы строки (d, бумага t) — те же 15 признаков СОСЕДНЕЙ по алфавиту бумаги на ту же дату d (цель своя); строки без значения соседа на d (27, все 2014–2015) в обучение контроля не входят.
После обучения утверждение `model_problems`: параметр действительно дошёл до модели (дамп: линейные листья, `[extra_trees: 1]`, доля признаков узла). Ключ (Д5) = хэш кода, входов и конфигурации.
Технический предел прогноза: ln f ≤ Z_CLIP (взрыв линейной экстраполяции даёт огромный, но конечный f; число срезанных строк — в журнале шага `n_clipped_hi`; у GF175 и контроля без линейных листьев срезов нет).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import NamedTuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import panel, train as T5
from models_v2.gl3v.lgbm_h5c import fit as F5C, inputs as I5C
from models_v2.gl3v.lgbm_h5n import spec
from models_v2.gl3v.t3 import core
from models_v2.gl3v.t3s3 import fit as f3
from models_v2.gl3v.t3s4 import fit as lf

HERE = Path(__file__).resolve().parent
Z_CLIP = 30.0  # ln f не выше (RV ~ e^-12…e^3; 30 — заведомо взрыв)


def code_sha() -> str:
    h = hashlib.sha256(F5C.code_sha().encode())
    for n in ("spec.py", "fit.py"):
        h.update(hashlib.sha256((HERE / n).read_bytes()).hexdigest().encode())
    return h.hexdigest()


def data_sha(paths) -> str:
    """Д5: панель, pit_v3, json h5, config (`panel.data_sha`)."""
    return panel.data_sha(paths)


def key_of(cfg: spec.Config, seed: int, A: int, dsha: str, code: str | None = None) -> str:
    body = json.dumps({"cfg": cfg.__dict__, "seed": seed, "anchor": A, "n": T5.spec.N_TREES, "zclip": Z_CLIP}, sort_keys=True, default=str)
    return hashlib.sha256(f"{body}|{code or code_sha()}|{dsha}".encode()).hexdigest()


class World(NamedTuple):
    P: pd.DataFrame  # панель dev
    pr: pd.DataFrame  # пары h5 (шкала О)
    X15: np.ndarray  # 15 входов GF175
    y: np.ndarray  # ln(RV + 1e-10) дня t+5
    Xn: np.ndarray  # те же 15 входов соседней бумаги на ту же дату d (контроль N); у строк без соседа — нули
    miss: np.ndarray  # маска строк без значения соседа на дату d


def foreign_matrix(pr: pd.DataFrame, X: np.ndarray) -> tuple:
    """(Xn, miss): входы соседней по алфавиту бумаги (`inputs.neighbor`) на ту же дату d — не позже d. Нет строки соседа на d — miss (нули); таких не больше N_DEFICIT_MAX и все до 2017 (иначе отказ)."""
    key = pd.Series(np.arange(len(pr)), index=pd.MultiIndex.from_arrays([pr["date"], pr["ticker"]]))
    if not key.index.is_unique:
        raise SystemExit("отказ: пары (дата, бумага) не уникальны")
    nb = pr["ticker"].map({t: I5C.neighbor(t) for t in set(pr["ticker"])})
    found = key.reindex(pd.MultiIndex.from_arrays([pr["date"], nb])).to_numpy()
    miss = np.isnan(found)
    Xn = np.zeros_like(X)
    Xn[~miss] = X[found[~miss].astype(int)]
    if miss.sum() > spec.N_DEFICIT_MAX or (miss.any() and pr.loc[miss, "date"].max() >= pd.Timestamp("2017-01-01")):
        raise SystemExit(f"отказ: строк без соседа {int(miss.sum())} (допустимо ≤ {spec.N_DEFICIT_MAX}, только до 2017)")
    return Xn, miss


def world(paths, log: list | None = None) -> World:
    P = panel.build_panel(paths, log)
    pr, X15, y, _ = panel.build_matrix(P)
    Xn, miss = foreign_matrix(pr, X15)
    return World(P, pr, X15, y, Xn, miss)


def params_for(cfg: spec.Config, sp: dict, seed: int, A: int) -> dict:
    """Параметры GF175 шага + новые параметры конфигурации."""
    return {**F5C.params(sp, seed, A), **dict(cfg.extra)}


def n_linear_leaves(m) -> tuple:
    """(число листьев с ненулевой линейной частью, макс |коэффициент|) по дампу модели."""
    n, mx = 0, 0.0
    stack = [t["tree_structure"] for t in m.booster_.dump_model()["tree_info"]]
    while stack:
        nd = stack.pop()
        if "leaf_index" in nd:
            c = nd.get("leaf_coeff") or []
            n += 1 if c else 0
            mx = max([mx] + [abs(v) for v in c])
        else:
            stack += [nd["left_child"], nd["right_child"]]
    return n, mx


def model_problems(m, cfg: spec.Config) -> list:
    """Утверждения: параметры конфигурации действительно в модели; выключенные — выключены (GF175 = обычные деревья)."""
    s, ex, bad = m.booster_.model_to_string(), dict(cfg.extra), []
    lin, et, bn, lam = bool(ex.get("linear_tree")), bool(ex.get("extra_trees")), float(ex.get("feature_fraction_bynode", 1.0)), float(ex.get("linear_lambda", 0.0))
    if ("is_linear=1" in s) != lin or f"[linear_tree: {int(lin)}]" not in s:
        bad.append(f"линейные листья: ожидалось {lin}, в модели иначе")
    if lin and (f"[linear_lambda: {lam:g}]" not in s or n_linear_leaves(m)[0] == 0):
        bad.append("linear_lambda не дошёл до модели или в дампе нет ни одного листа с коэффициентами")
    if f"[extra_trees: {int(et)}]" not in s:
        bad.append(f"extra_trees: ожидалось {et}, в модели иначе")
    if f"[feature_fraction_bynode: {bn:g}]" not in s:
        bad.append(f"feature_fraction_bynode: ожидалось {bn:g}, в модели иначе")
    return bad


def train_rows(cfg: spec.Config, w: World, A: int, sp: dict) -> tuple:
    """(строки обучения якоря A, сколько снято): как у базы; контроль N — без строк, где нет значения соседа (маска miss)."""
    return F5C.fit_rows(w.pr, A, sp, w.miss if cfg.control else np.zeros(len(w.pr), bool))


def fit_model(X: np.ndarray, y: np.ndarray, rows: np.ndarray, p: dict, cfg: spec.Config) -> lgb.LGBMRegressor:
    m = lgb.LGBMRegressor(**p).fit(X[rows], y[rows])
    n = m.booster_.num_trees()  # у контроля N (чужие признаки) LightGBM вправе остановиться раньше — нет разбиения с достаточным приростом; у кандидатов и базы число деревьев строгое
    assert n == p["n_estimators"] or (cfg.control and 0 < n < p["n_estimators"]), f"число деревьев {n} не равно заданному {p['n_estimators']}"
    bad = model_problems(m, cfg)
    if bad:
        raise AssertionError("; ".join(bad))
    return m


def predict(m, X: np.ndarray, te: np.ndarray) -> tuple:
    """(f, число срезанных сверху строк): f = max(exp(min(ln-прогноз, Z_CLIP)), EPS)."""
    z = m.predict(X[te])
    hi = int((z > Z_CLIP).sum())
    return np.clip(np.exp(np.minimum(z, Z_CLIP)), core.EPS, None), hi


def step(cfg: spec.Config, w: World, A: int, seed: int, n_trees: int | None = None) -> dict:
    """Шаг (конфигурация, зерно, якорь): {'test': кадр date, ticker, rv, tp, f; 'meta'}. n_trees — только для тестов на малой синтетике."""
    pr, sp, t0 = w.pr, T5.gf_spec(), time.time()
    rows, removed = train_rows(cfg, w, A, sp)
    p = params_for(cfg, sp, seed, A)
    if n_trees:
        p["n_estimators"] = n_trees
    X = w.Xn if cfg.control else w.X15
    m, parts, hi = fit_model(X, w.y, rows, p, cfg), [], 0
    for Y in spec.YEARS:
        if f3.model_year(Y, T5.spec.REFIT) != A:
            continue
        te = pr.index[pr["date"].dt.year == Y].to_numpy()
        assert not (cfg.control and w.miss[te].any()), "в оценке есть строка без значения соседа"
        f, h = predict(m, X, te)
        hi += h
        parts.append(pr.loc[te, ["date", "ticker"]].assign(rv=pr.loc[te, "y"].to_numpy(), tp=pr.loc[te, "tp"].to_numpy(), f=f))
    df = pd.concat(parts, ignore_index=True)
    if not (np.isfinite(df["f"]).all() and (df["f"] > 0).all()):
        raise SystemExit(f"отказ: непригодный прогноз {cfg.id}, якорь {A}, зерно {seed}")
    nl, mx = n_linear_leaves(m)
    meta = {"anchor": A, "seed": seed, "n_fit": int(len(rows)), "n_excluded": removed, "n_models": 1, "n_trees": int(m.booster_.num_trees()), "leaves": f3.leaves(m), "n_inputs": int(X.shape[1]),
            "max_tp_fit": str(pr.loc[rows, "tp"].max().date()), "n_nan": int(np.isnan(X).sum()), "n_linear_leaves": nl, "max_abs_coef": mx, "n_clipped_hi": hi, "n_extra": json.dumps(dict(cfg.extra)),
            "fit_sec": round(time.time() - t0, 3), "n_jobs": lf.NJOBS, "lightgbm": lgb.__version__}
    return {"test": df, "meta": meta}


def run_config(cfg_id: str, paths, budget_s: float, out=spec.OUT, w: World | None = None) -> tuple:
    """Обучает недостающие шаги конфигурации в пределах бюджета: (готово, всего, секунд)."""
    if cfg_id not in spec.STORED:
        raise SystemExit(f"отказ: {cfg_id} не хранится (проверка пути или готовый ряд `lgbm_h5c`)")
    cfg, t0 = spec.CONFIGS[cfg_id], time.time()
    w = w or world(paths)
    dsha, code, done, last, total = data_sha(paths), code_sha(), 0, 0.0, len(spec.SEEDS) * len(spec.ANCHORS)
    for seed in spec.SEEDS:
        for A in spec.ANCHORS:
            key = key_of(cfg, seed, A, dsha, code)
            if T5.have(cfg_id, seed, A, key, out):
                done += 1
                continue
            if time.time() - t0 + last > budget_s:
                continue
            t1 = time.time()
            T5.save(step(cfg, w, A, seed), cfg_id, key, dsha, code, out)
            last, done = time.time() - t1, done + 1
            print(f"{cfg_id} seed={seed} anchor={A} готов за {last:.1f} с", flush=True)
    return done, total, time.time() - t0


def load_raw(cfg_id: str, paths, out=spec.OUT) -> tuple:
    """(кадры зёрен date, ticker, rv, tp, f; мета шагов). B0 — готовый ряд `lgbm_h5c`. Нет шага с текущим ключом — отказ; дата или t⁺ позже границы dev — отказ."""
    if cfg_id in spec.BASES:
        return F5C.load_raw(cfg_id, paths)
    cfg, dsha, code, frames, metas = spec.CONFIGS[cfg_id], data_sha(paths), code_sha(), [], []
    for seed in spec.SEEDS:
        parts = []
        for A in spec.ANCHORS:
            key = key_of(cfg, seed, A, dsha, code)
            if not T5.have(cfg_id, seed, A, key, out):
                raise SystemExit(f"отказ: нет шага {cfg_id} seed={seed} якорь {A} с текущим ключом — обучить командой --fit {cfg_id}")
            parts.append(pd.read_parquet(T5.path_of(cfg_id, seed, A, key, "parquet", out)))
            metas.append(json.loads(T5.path_of(cfg_id, seed, A, key, "json", out).read_text()))
        d = pd.concat(parts, ignore_index=True)
        if d["date"].max() > spec.CUT or d["tp"].max() > spec.CUT:
            raise SystemExit(f"отказ: ряд {cfg_id} seed={seed} содержит дату или t⁺ позже {spec.CUT.date()}")
        frames.append(d[["date", "ticker", "rv", "tp", "f"]].sort_values(["date", "ticker"]).reset_index(drop=True))
    return frames, metas


def status(paths, out=spec.OUT) -> tuple:
    """(строки по конфигурациям, моделей бустинга готово, устаревших файлов)."""
    dsha, code, rows, total, stale = data_sha(paths), code_sha(), [], 0, 0
    for cid in spec.STORED:
        cfg = spec.CONFIGS[cid]
        ks = [(s, A, key_of(cfg, s, A, dsha, code)) for s in spec.SEEDS for A in spec.ANCHORS]
        ok = [json.loads(T5.path_of(cid, s, A, k, "json", out).read_text()) for s, A, k in ks if T5.have(cid, s, A, k, out)]
        st = len(list(Path(out).glob(f"{cid}.h5.s*.a*.json"))) - len(ok) if Path(out).exists() else 0
        rows.append({"id": cid, "done": len(ok), "of": len(ks), "models": sum(m["n_models"] for m in ok), "stale": st, "fit_sec": round(sum(m["fit_sec"] for m in ok), 2),
                     "linear_leaves": sum(m["n_linear_leaves"] for m in ok), "clipped_hi": sum(m["n_clipped_hi"] for m in ok)})
        total, stale = total + sum(m["n_models"] for m in ok), stale + st
    return rows, total, stale
