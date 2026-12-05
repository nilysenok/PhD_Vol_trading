"""Обучение моделей якорей конфигураций листа (B0, H5-18, H5-19 и их контроли) с сохранением по шагам и возобновлением.

Модель якоря A ∈ {2017, 2019, 2021} × зерно — `upr8.gbm.lgb_fit_model` без правки (175 деревьев, 8 листьев, P-деление, утверждения о t⁺); матрица шире на добавленные входы.
Шаг = (конфигурация, зерно, якорь): файл `<id>.h5.s<зерно>.a<якорь>.<ключ12>.parquet` + `.json`. Ключ (Д5) = хэш кода, входов и полной конфигурации; чужой ключ — промах кэша.
Готовый шаг не перезаписывается. Потоков LightGBM 2 (`t3s4.fit.NJOBS`).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import market, panel, spec
from models_v2.gl3v.t3 import core, eng, fstage
from models_v2.gl3v.t3c5 import fit as f5
from models_v2.gl3v.t3c6 import fit as f6
from models_v2.gl3v.t3s3 import fit as f3
from models_v2.gl3v.t3s4 import fit as lf
from models_v2.gl3v.upr8 import gbm
from models_v2.gl3v.us import spec as US

HERE = Path(__file__).resolve().parent


def code_sha() -> str:
    """sha256 кода обучения: наши panel/market/train/spec и закрытые модули, через которые считается шаг (только чтение)."""
    h = hashlib.sha256()
    for p in [HERE / n for n in ("panel.py", "market.py", "train.py", "spec.py")] + [Path(m.__file__) for m in (gbm, lf, f3, eng, core)]:
        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode())
    return h.hexdigest()


def key_of(cfg: spec.Config, seed: int, A: int, dsha: str, code: str | None = None) -> str:
    body = json.dumps({"cfg": cfg.__dict__, "seed": seed, "anchor": A, "n": spec.N_TREES, "group": spec.GROUP, "min_tickers": spec.MIN_TICKERS, "shift": spec.SHIFT}, sort_keys=True, default=str)
    return hashlib.sha256(f"{body}|{code or code_sha()}|{dsha}".encode()).hexdigest()


def path_of(cfg_id: str, seed: int, A: int, key: str, ext: str = "parquet", out=spec.OUT) -> Path:
    return Path(out) / f"{cfg_id}.h5.s{seed}.a{A}.{key[:12]}.{ext}"


def have(cfg_id: str, seed: int, A: int, key: str, out=spec.OUT) -> bool:
    return path_of(cfg_id, seed, A, key, "parquet", out).exists() and path_of(cfg_id, seed, A, key, "json", out).exists()


def lgb_cfg() -> gbm.LCfg:
    return gbm.LCfg(spec.N_TREES, "fit", spec.REFIT, spec.GROUP, spec.SEEDS)


def gf_spec() -> dict:
    """Спецификация GF175 (= `S2.spec_of(f3.STATE)[0]`): U5 с HP шагов 2022+ как медиана 2018–2021, листьев вдвое·8 меньше (L4: n/16), общие HP шага 2022 на все годы.
    Собрана из тех же функций, но без сверки с записанным `T3-FULL` (файл окна full не читается): HP шагов ≥ 2022 здесь не используются (dev)."""
    s, _, _ = fstage.final_spec(spec.H)
    s = f5.hp_ext(s)
    d = US.CAND["L4"][2]
    s = f6._leaves(s, spec.H, lambda n: max(4 if d == 2 else 2, round(n / d)))
    common = json.loads(json.dumps(s["hp_by_year"]["2022"]))
    s["hp_by_year"] = {str(y): json.loads(json.dumps(common)) for y in range(2017, 2027)}
    return s


def fit_step(pr, X, y, A: int, seed: int) -> dict:
    """Модель якоря A на матрице X (все столбцы) и её прогноз строк годов якоря: {'test': кадр date, ticker, rv, tp, f; 'meta': …}."""
    sp = gf_spec()
    t0 = time.time()
    m, cols, n_fit = gbm.lgb_fit_model(pr, X, y, A, sp, seed, lgb_cfg())
    fit, _, _, _ = eng.make_split(pr, A, sp)
    parts = []
    for Y in spec.YEARS:
        if f3.model_year(Y, spec.REFIT) != A:
            continue
        te = pr.index[pr["date"].dt.year == Y].to_numpy()
        parts.append(pr.loc[te, ["date", "ticker"]].assign(rv=pr.loc[te, "y"].to_numpy(), tp=pr.loc[te, "tp"].to_numpy(), f=eng._pred(m, X[:, cols], te)))
    df = pd.concat(parts, ignore_index=True)
    if not (np.isfinite(df["f"]).all() and (df["f"] > 0).all()):
        raise SystemExit(f"отказ: непригодный прогноз якоря {A}, зерно {seed}")
    meta = {"anchor": A, "seed": seed, "n_fit": int(n_fit), "n_trees": int(m.booster_.num_trees()), "leaves": f3.leaves(m), "n_inputs": int(X.shape[1]),
            "max_tp_fit": str(pr.loc[fit, "tp"].max().date()), "n_nan": int(np.isnan(X).sum()), "fit_sec": round(time.time() - t0, 3), "n_jobs": lf.NJOBS, "lightgbm": __import__("lightgbm").__version__}
    return {"test": df, "meta": meta}


def save(res: dict, cfg_id: str, key: str, dsha: str, code: str, out=spec.OUT) -> None:
    m = res["meta"]
    pq, js = path_of(cfg_id, m["seed"], m["anchor"], key, "parquet", out), path_of(cfg_id, m["seed"], m["anchor"], key, "json", out)
    if pq.exists() or js.exists():
        raise FileExistsError(f"ряд уже записан, перезапись отказана: {pq.name}")
    Path(out).mkdir(parents=True, exist_ok=True)
    res["test"].to_parquet(pq.with_suffix(".tmp"))
    os.replace(pq.with_suffix(".tmp"), pq)
    js.write_text(json.dumps({**m, "id": cfg_id, "key": key, "code_sha": code, "data_sha": dsha}, indent=1, ensure_ascii=False))


def world(paths: spec.Paths, log: list | None = None) -> tuple:
    """(панель, pr, X15, y) dev."""
    P = panel.build_panel(paths, log)
    pr, X, y, _ = panel.build_matrix(P)
    return P, pr, X, y


def run_config(cfg_id: str, paths: spec.Paths, budget_s: float, out=spec.OUT, w: tuple | None = None) -> tuple:
    """Обучает недостающие шаги конфигурации в пределах бюджета: (готово, всего, секунд). `w` — (P, pr, X15, y) для тестов."""
    cfg, t0 = spec.CONFIGS[cfg_id], time.time()
    P, pr, X15, y = w or world(paths)
    X = market.assemble(pr, X15, market.inputs(P, cfg), cfg.extra)
    dsha, code, done, last = panel.data_sha(paths), code_sha(), 0, 0.0
    for seed in spec.SEEDS:
        for A in spec.ANCHORS:
            key = key_of(cfg, seed, A, dsha, code)
            if have(cfg_id, seed, A, key, out):
                done += 1
                continue
            if time.time() - t0 + last > budget_s:
                continue
            t1 = time.time()
            save(fit_step(pr, X, y, A, seed), cfg_id, key, dsha, code, out)
            last, done = time.time() - t1, done + 1
            print(f"{cfg_id} seed={seed} anchor={A} готов за {last:.1f} с", flush=True)
    return done, len(spec.SEEDS) * len(spec.ANCHORS), time.time() - t0


def load_config(cfg_id: str, paths: spec.Paths, out=spec.OUT) -> tuple:
    """(кадры по зёрнам date, ticker, rv, tp, f; мета шагов); нет шага с текущим ключом — отказ."""
    cfg, dsha, code, frames, metas = spec.CONFIGS[cfg_id], panel.data_sha(paths), code_sha(), [], []
    for seed in spec.SEEDS:
        parts = []
        for A in spec.ANCHORS:
            key = key_of(cfg, seed, A, dsha, code)
            if not have(cfg_id, seed, A, key, out):
                raise SystemExit(f"отказ: нет шага {cfg_id} seed={seed} якорь {A} с текущим ключом — обучить командой --fit {cfg_id}")
            parts.append(pd.read_parquet(path_of(cfg_id, seed, A, key, "parquet", out)))
            metas.append(json.loads(path_of(cfg_id, seed, A, key, "json", out).read_text()))
        d = pd.concat(parts, ignore_index=True)
        if d["date"].max() > spec.CUT or d["tp"].max() > spec.CUT:
            raise SystemExit(f"отказ: ряд {cfg_id} seed={seed} содержит дату или t⁺ позже {spec.CUT.date()}")
        frames.append(d.sort_values(["date", "ticker"]).reset_index(drop=True))
    return frames, metas


def status(paths: spec.Paths, out=spec.OUT) -> tuple:
    """(строки по конфигурациям, готово моделей, устаревших файлов)."""
    dsha, code, rows, total, stale = panel.data_sha(paths), code_sha(), [], 0, 0
    for cid, cfg in spec.CONFIGS.items():
        ok = [json.loads(path_of(cid, s, A, key_of(cfg, s, A, dsha, code), "json", out).read_text()) for s in spec.SEEDS for A in spec.ANCHORS if have(cid, s, A, key_of(cfg, s, A, dsha, code), out)]
        st = len(list(Path(out).glob(f"{cid}.h5.s*.a*.json"))) - len(ok) if Path(out).exists() else 0
        rows.append({"id": cid, "done": len(ok), "of": 9, "stale": st, "fit_sec": round(sum(m["fit_sec"] for m in ok), 2), "n_inputs": ok[0]["n_inputs"] if ok else None, "n_nan": ok[0]["n_nan"] if ok else None})
        total, stale = total + len(ok), stale + st
    return rows, total, stale
