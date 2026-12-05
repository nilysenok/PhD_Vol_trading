"""Обучение шагов листа: GF175 (15 входов) + z̃(turn5) [+ z̃(onsh22)] по дате d, без правки закрытых пакетов.

Шаг = (конфигурация, зерно, якорь): модель якоря и прогноз строк его годов — `lgbm_h5c.fit.step` (общая модель; настройки GF175 `gbm.lgb_params`, 175 деревьев × 8 листьев, потоков 2; без исключения пар IRAO, Т52);
матрица шире на столбцы признаков (пустые остаются пустыми). Файлы и запись шага — `lgbm_h5b.train` (`<id>.h5.s<зерно>.a<якорь>.<ключ12>.parquet` + `.json`).
Ключ (Д5) = хэш кода, входов (панель, таблица признаков) и полной конфигурации с составом столбцов; готовый шаг не перезаписывается.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import panel, train as T5
from models_v2.gl3v.lgbm_h5c import fit as F5C, inputs as I5C, spec as S5C
from models_v2.gl3v.lgbm_h5t import feat, spec

HERE = Path(__file__).resolve().parent


def code_sha() -> str:
    h = hashlib.sha256(F5C.code_sha().encode())
    for n in ("spec.py", "feat.py", "fit.py"):
        h.update(hashlib.sha256((HERE / n).read_bytes()).hexdigest().encode())
    return h.hexdigest()


def data_sha(paths) -> str:
    """Д5: панель, pit_v3, json h5, config (`panel.data_sha`) + таблица признаков листа."""
    h = hashlib.sha256(panel.data_sha(paths).encode())
    h.update(hashlib.sha256(spec.ZT.read_bytes()).hexdigest().encode())
    return h.hexdigest()


def key_of(cfg: spec.Config, seed: int, A: int, dsha: str, code: str | None = None) -> str:
    body = json.dumps({"cfg": cfg.__dict__, "cols": spec.input_cols(cfg), "seed": seed, "anchor": A, "n": T5.spec.N_TREES}, sort_keys=True, default=str)
    return hashlib.sha256(f"{body}|{code or code_sha()}|{dsha}".encode()).hexdigest()


class World(NamedTuple):
    P: pd.DataFrame  # панель dev
    pr: pd.DataFrame  # пары h5 (шкала О)
    X15: np.ndarray  # 15 входов GF175
    y: np.ndarray  # ln(RV + 1e-10)
    Z: pd.DataFrame  # таблица признаков листа (date, ticker, z_*, zt_*, zn_*, zs_*)


def world(paths, log: list | None = None, Z: pd.DataFrame | None = None) -> World:
    P = panel.build_panel(paths, log)
    pr, X15, y, _ = panel.build_matrix(P)
    return World(P, pr, X15, y, feat.table() if Z is None else Z)


def matrix(cfg: spec.Config, w: World) -> np.ndarray:
    """X: 15 входов GF175 + столбцы признаков ступени (или контроля) по ключу (d, бумага); у B0 — X15 (вложение)."""
    cols = spec.input_cols(cfg)
    return w.X15 if not cols else np.column_stack([w.X15, feat.attach(w.pr, w.Z, cols)])


def step(cfg: spec.Config, w: World, X: np.ndarray, A: int, seed: int) -> dict:
    """Шаг: прогноз строк годов якоря A (`lgbm_h5c.fit.step`, общая модель, без HAR-опоры и без исключения IRAO)."""
    h5w = I5C.World(w.P, w.pr, w.X15, w.y, pd.DataFrame())
    return F5C.step(S5C.Config(cfg.id, "pool", excl=False), h5w, X, None, np.zeros(len(w.pr), bool), A, seed)


def run_config(cfg_id: str, paths, budget_s: float, out=spec.OUT, w: World | None = None) -> tuple:
    """Обучает недостающие шаги конфигурации в пределах бюджета: (готово, всего, секунд)."""
    cfg, t0 = spec.CONFIGS[cfg_id], time.time()
    w = w or world(paths)
    X = matrix(cfg, w)
    dsha, code, done, last = data_sha(paths), code_sha(), 0, 0.0
    for seed in spec.SEEDS:
        for A in spec.ANCHORS:
            key = key_of(cfg, seed, A, dsha, code)
            if T5.have(cfg_id, seed, A, key, out):
                done += 1
                continue
            if time.time() - t0 + last > budget_s:
                continue
            t1 = time.time()
            T5.save(step(cfg, w, X, A, seed), cfg_id, key, dsha, code, out)
            last, done = time.time() - t1, done + 1
            print(f"{cfg_id} seed={seed} anchor={A} готов за {last:.1f} с", flush=True)
    return done, len(spec.SEEDS) * len(spec.ANCHORS), time.time() - t0


def load_raw(cfg_id: str, paths, out=spec.OUT) -> tuple:
    """(кадры зёрен date, ticker, rv, tp, f; мета шагов); нет шага с текущим ключом — отказ; дата или t⁺ позже границы dev — отказ."""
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
    for cid, cfg in spec.CONFIGS.items():
        ks = [(s, A, key_of(cfg, s, A, dsha, code)) for s in spec.SEEDS for A in spec.ANCHORS]
        ok = [json.loads(T5.path_of(cid, s, A, k, "json", out).read_text()) for s, A, k in ks if T5.have(cid, s, A, k, out)]
        st = len(list(Path(out).glob(f"{cid}.h5.s*.a*.json"))) - len(ok) if Path(out).exists() else 0
        rows.append({"id": cid, "done": len(ok), "of": 9, "models": sum(m["n_models"] for m in ok), "stale": st, "fit_sec": round(sum(m["fit_sec"] for m in ok), 2), "n_inputs": ok[0]["n_inputs"] if ok else None})
        total, stale = total + sum(m["n_models"] for m in ok), stale + st
    return rows, total, stale
