"""Ряды по шагам (зерно, год): ключ (Д5) = хэш кода обучения, входов, полной конфигурации; запись атомарна; возобновление — готовые шаги пропускаются.

Имя файла несёт первые 12 знаков ключа: смена кода, входов или конфигурации даёт промах кэша (старый файл остаётся нетронутым и в `--status` помечается «устарел»).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h22h import har, members as M
from models_v2.gl3v.lgbm_h22n import panel
from models_v2.gl3v.lgbm_h22n import members as NM
from models_v2.gl3v.t3 import c2core, core, eng
from models_v2.gl3v.t3c3 import fit as f3
from models_v2.gl3v.t3c7 import fit as f7

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "data/regen/gl3v_lgbm/h22h"
HERE = Path(__file__).resolve().parent


def code_sha() -> str:
    """sha256 кода обучения: наши `har.py`, `members.py`, панель и проверка окна листа H22N, закрытые модули (только чтение)."""
    h = hashlib.sha256()
    for p in (HERE / "har.py", HERE / "members.py", Path(panel.__file__), Path(NM.__file__), Path(eng.__file__), Path(core.__file__), Path(c2core.__file__), Path(f3.__file__),
              Path(f7.__file__), Path(data.__file__)):
        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode())
    return h.hexdigest()


def data_sha(root) -> str:
    """Хэш входов (Д5): входы панели (`panel.data_sha`) и sha256 списка задетых пар."""
    return hashlib.sha256(f"{panel.data_sha(root)}|{har.PARY_SHA}".encode()).hexdigest()


def key_of(name: str, seed: int, Y: int, dsha: str, code: str | None = None) -> str:
    cols = data.feature_names("diss")
    cfg = json.dumps({"member": name, "spec": M.SPEC[name], "seed": seed, "year": Y, "params": M.params(name, seed, Y, cols), "min_rows": har.MIN_ROWS, "regs": har.REGS}, sort_keys=True, default=str)
    return hashlib.sha256(f"{cfg}|{code or code_sha()}|{dsha}".encode()).hexdigest()


def path_of(name: str, seed: int, Y: int, key: str, ext: str = "parquet", out: Path = OUT) -> Path:
    return Path(out) / f"{name}.h22.s{seed}.y{Y}.{key[:12]}.{ext}"


def have(name: str, seed: int, Y: int, key: str, out: Path = OUT) -> bool:
    return path_of(name, seed, Y, key, "parquet", out).exists() and path_of(name, seed, Y, key, "json", out).exists()


def save(res: dict, key: str, dsha: str, code: str, out: Path = OUT) -> None:
    """Атомарная запись шага; существующий файл с тем же ключом не перезаписывается."""
    m = res["meta"]
    pq, js = path_of(m["member"], m["seed"], m["year"], key, "parquet", out), path_of(m["member"], m["seed"], m["year"], key, "json", out)
    if pq.exists() or js.exists():
        raise FileExistsError(f"ряд уже записан, перезапись отказана: {pq.name}")
    Path(out).mkdir(parents=True, exist_ok=True)
    res["test"].to_parquet(pq.with_suffix(".tmp"))
    os.replace(pq.with_suffix(".tmp"), pq)
    js.write_text(json.dumps({**m, "key": key, "code_sha": code, "data_sha": dsha}, indent=1, ensure_ascii=False))


def run_member(name: str, root, budget_s: float, out: Path = OUT, matrix=None, excl=None) -> tuple:
    """Обучает недостающие шаги ряда, пока не вышел бюджет; (готово шагов, всего шагов, секунд). `matrix` = (pr, X, y, cols), `excl` — для тестов."""
    t0, (pr, X, y, cols) = time.time(), matrix or panel.build_matrix(root)
    excl = har.excluded(pr, har.read_pary()) if excl is None else excl
    dsha, code, done, last = data_sha(root), code_sha(), 0, 0.0
    for seed in M.SEEDS:
        for Y in M.YEARS:
            key = key_of(name, seed, Y, dsha, code)
            if have(name, seed, Y, key, out):
                done += 1
                continue
            if time.time() - t0 + last > budget_s:
                continue
            t1 = time.time()
            save(M.fit_step(name, pr, X, y, cols, Y, seed, excl), key, dsha, code, out)
            last, done = time.time() - t1, done + 1
            print(f"{name} seed={seed} year={Y} готов за {last:.0f} с", flush=True)
    return done, len(M.SEEDS) * len(M.YEARS), time.time() - t0


def load_member(name: str, root, out: Path = OUT) -> tuple:
    """(кадры по зёрнам {seed: DataFrame date, ticker, rv, f}, мета шагов); нет шага с текущим ключом — отказ."""
    dsha, code, frames, metas = data_sha(root), code_sha(), {}, []
    for seed in M.SEEDS:
        parts = []
        for Y in M.YEARS:
            key = key_of(name, seed, Y, dsha, code)
            if not have(name, seed, Y, key, out):
                raise SystemExit(f"отказ: нет шага {name} seed={seed} год {Y} с текущим ключом (код/входы/конфигурация) — обучить командой --fit {name}")
            parts.append(pd.read_parquet(path_of(name, seed, Y, key, "parquet", out)))
            metas.append(json.loads(path_of(name, seed, Y, key, "json", out).read_text()))
        frames[seed] = pd.concat(parts, ignore_index=True)
        if frames[seed]["date"].max() > panel.CUT:
            raise SystemExit(f"отказ: ряд {name} seed={seed} содержит дату позже {panel.CUT.date()}")
    return frames, metas


def status(root, out: Path = OUT) -> list:
    """Строки состояния по рядам: готово шагов / нужно, устаревшие файлы, число деревьев, секунд."""
    dsha, code, rows = data_sha(root), code_sha(), []
    for nm in M.SERIES:
        ok = [json.loads(path_of(nm, s, Y, k, "json", out).read_text()) for s in M.SEEDS for Y in M.YEARS
              if have(nm, s, Y, (k := key_of(nm, s, Y, dsha, code)), out)]
        stale = len(list(Path(out).glob(f"{nm}.h22.s*.json"))) - len(ok) if Path(out).exists() else 0
        rows.append({"member": nm, "done": f"{len(ok)}/{M.TOTAL}", "stale_files": stale, "wall_s": round(sum(m["wall_s"] for m in ok), 1),
                     "n_trees_mean": round(float(sum(m["n_trees"] for m in ok) / max(1, len(ok))), 1)})
    return rows
