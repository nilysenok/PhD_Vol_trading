"""Ряды по шагам (зерно, год): ключ (Д5) = хэш кода обучения, входов и полной конфигурации; запись атомарна, готовый шаг не перезаписывается; возобновление — готовые шаги пропускаются.

Имя файла несёт первые 12 знаков ключа: смена кода, входов или конфигурации даёт промах кэша. У общих моделей (F3x, MONx) рядом пишется сырой ln-прогноз на всех строках панели (`.raw.npy`) —
из него H41 берёт init_score; ключ H41 включает ключ F3x того же шага.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h22n import panel
from models_v2.gl3v.lgbm_h22t import reglam as rg, shagi_t
from models_v2.gl3v.t3 import core, eng
from models_v2.gl3v.t3c3 import fit as f3
from models_v2.gl3v.t3c7 import fit as f7

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "data/regen/gl3v_lgbm/h22t"
HERE = Path(__file__).resolve().parent
KINDS = rg.GLOBAL + rg.TICK
TOTAL = {"F3x": 15, "MONx": 15, "H40": 255, "H41": 255, "H42": 255}  # обучений на вид (малых моделей у H40…H42)


def code_sha() -> str:
    """sha256 кода обучения: reglam.py, shagi_t.py, панель `lgbm_h22n` и закрытые модули шага (только чтение)."""
    h = hashlib.sha256()
    for p in (HERE / "reglam.py", HERE / "shagi_t.py", Path(panel.__file__), Path(eng.__file__), Path(core.__file__), Path(f3.__file__), Path(f7.__file__), Path(data.__file__)):
        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode())
    return h.hexdigest()


def data_sha(root) -> str:
    """Хэш входов (Д5): входы панели `lgbm_h22n` и sha PARY.csv."""
    return hashlib.sha256(f"{panel.data_sha(root)}|{rg.PARY_SHA}".encode()).hexdigest()


def key_of(kind: str, seed: int, Y: int, dsha: str, code: str, init_key: str | None = None) -> str:
    spec = f3.noes_spec()
    cfg = {"kind": kind, "seed": seed, "year": Y, "params": rg.base_params(spec, seed, Y, spec["ntrees"][0]), "leaves": rg.LEAVES, "mc": [rg.MC_MIN, rg.MC_FRAC],
           "cap": rg.CAP.get(kind), "init_key": init_key}
    return hashlib.sha256(f"{json.dumps(cfg, sort_keys=True, default=str)}|{code}|{dsha}".encode()).hexdigest()


def full_key(kind: str, seed: int, Y: int, dsha: str, code: str) -> str:
    """Ключ шага; у H41 включает ключ F3x того же шага и зерна."""
    return key_of(kind, seed, Y, dsha, code, key_of("F3x", seed, Y, dsha, code) if kind == "H41" else None)


def path_of(kind: str, seed: int, Y: int, key: str, ext: str, out: Path = OUT) -> Path:
    return Path(out) / f"{kind}.h22.s{seed}.y{Y}.{key[:12]}.{ext}"


def exts(kind: str) -> tuple:
    return ("parquet", "json", "raw.npy") if kind in rg.GLOBAL else ("parquet", "json")


def have(kind: str, seed: int, Y: int, key: str, out: Path = OUT) -> bool:
    return all(path_of(kind, seed, Y, key, e, out).exists() for e in exts(kind))


def save(res: dict, key: str, dsha: str, code: str, out: Path = OUT) -> None:
    """Атомарная запись шага; существующий файл с тем же ключом не перезаписывается."""
    m = res["meta"]
    paths = {e: path_of(m["kind"], m["seed"], m["year"], key, e, out) for e in exts(m["kind"])}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError(f"шаг уже записан, перезапись отказана: {paths['json'].name}")
    Path(out).mkdir(parents=True, exist_ok=True)
    if "raw" in res:
        tmp = paths["raw.npy"].with_name(paths["raw.npy"].name + ".tmp")
        with open(tmp, "wb") as fh:
            np.save(fh, res["raw"])
        os.replace(tmp, paths["raw.npy"])
    res["test"].to_parquet(paths["parquet"].with_suffix(".tmp"))
    os.replace(paths["parquet"].with_suffix(".tmp"), paths["parquet"])
    paths["json"].write_text(json.dumps({**m, "key": key, "code_sha": code, "data_sha": dsha}, indent=1, ensure_ascii=False, default=float))


def world(root) -> tuple:
    """(pr, X, y, cols, excl): панель шкалы О dev, маска 23 задетых пар IRAO (число обязано быть 23)."""
    pr, X, y, cols = panel.build_matrix(root)
    excl = rg.defect_mask(pr, rg.read_pairs())
    if int(excl.sum()) != rg.N_PAIRS:
        raise SystemExit(f"отказ: в панели {int(excl.sum())} задетых пар вместо {rg.N_PAIRS}")
    return pr, X, y, cols, excl


def load_raw(seed: int, Y: int, dsha: str, code: str, out: Path = OUT) -> np.ndarray:
    """Сырой ln-прогноз F3x шага (init_score H41); нет шага с текущим ключом — отказ."""
    key = key_of("F3x", seed, Y, dsha, code)
    if not have("F3x", seed, Y, key, out):
        raise SystemExit(f"отказ: нет шага F3x seed={seed} год {Y} с текущим ключом — init_score невозможен; обучить `--fit F3x`")
    return np.load(path_of("F3x", seed, Y, key, "raw.npy", out))


def run_kind(kind: str, root, budget_s: float, seeds=rg.SEEDS, out: Path = OUT, w=None) -> tuple:
    """Обучает недостающие шаги вида kind (зёрна seeds) в пределах бюджета; (готово шагов, всего шагов, секунд). `w` — результат `world` (для тестов)."""
    t0, (pr, X, y, cols, excl) = time.time(), w or world(root)
    dsha, code, done, last = data_sha(root), code_sha(), 0, 0.0
    for seed in seeds:
        for Y in rg.YEARS:
            key = full_key(kind, seed, Y, dsha, code)
            if have(kind, seed, Y, key, out):
                done += 1
                continue
            if time.time() - t0 + last > budget_s:
                continue
            t1 = time.time()
            if kind in rg.GLOBAL:
                res = shagi_t.global_step(kind, pr, X, y, cols, Y, seed, excl)
            else:
                res = shagi_t.ticker_step(kind, pr, X, y, cols, Y, seed, excl, load_raw(seed, Y, dsha, code, out) if kind == "H41" else None)
            save(res, key, dsha, code, out)
            last, done = time.time() - t1, done + 1
            print(f"{kind} seed={seed} year={Y} готов за {last:.0f} с", flush=True)
    return done, len(seeds) * len(rg.YEARS), time.time() - t0


def load_kind(kind: str, root, out: Path = OUT) -> tuple:
    """(кадры по зёрнам {seed: DataFrame date, ticker, rv, f[, f_alien]}, мета шагов); нет шага с текущим ключом — отказ."""
    dsha, code, frames, metas = data_sha(root), code_sha(), {}, []
    for seed in rg.SEEDS:
        parts = []
        for Y in rg.YEARS:
            key = full_key(kind, seed, Y, dsha, code)
            if not have(kind, seed, Y, key, out):
                raise SystemExit(f"отказ: нет шага {kind} seed={seed} год {Y} с текущим ключом (код/входы/конфигурация) — обучить командой --fit {kind}")
            parts.append(pd.read_parquet(path_of(kind, seed, Y, key, "parquet", out)))
            metas.append(json.loads(path_of(kind, seed, Y, key, "json", out).read_text()))
        frames[seed] = pd.concat(parts, ignore_index=True)
        if frames[seed]["date"].max() > panel.CUT:
            raise SystemExit(f"отказ: ряд {kind} seed={seed} содержит дату позже {panel.CUT.date()}")
    return frames, metas


def status(root, out: Path = OUT) -> list:
    """Строки состояния по видам: готово моделей / нужно, устаревшие файлы, секунд."""
    dsha, code, rows = data_sha(root), code_sha(), []
    for kind in KINDS:
        ok = [json.loads(path_of(kind, s, Y, full_key(kind, s, Y, dsha, code), "json", out).read_text()) for s in rg.SEEDS for Y in rg.YEARS if have(kind, s, Y, full_key(kind, s, Y, dsha, code), out)]
        stale = len(list(Path(out).glob(f"{kind}.h22.s*.json"))) - len(ok) if Path(out).exists() else 0
        rows.append({"kind": kind, "models_done": sum(m.get("n_models", 1) for m in ok), "models_total": TOTAL[kind], "stale_files": stale, "wall_s": round(sum(m["wall_s"] for m in ok), 1)})
    return rows
