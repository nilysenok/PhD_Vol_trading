"""Ряды членов по шагам (зерно, год): ключ (Д5) = хэш кода обучения, входов, полной конфигурации; запись атомарна; возобновление — готовые шаги пропускаются.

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
from models_v2.gl3v.lgbm_h22n import members as M, panel
from models_v2.gl3v.t3 import c2core, core, eng
from models_v2.gl3v.t3c3 import fit as f3

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "data/regen/gl3v_lgbm/h22n"
HERE = Path(__file__).resolve().parent
TOTAL = {"F3k": 15, "H29": 15, "H30": 15, "H31": 75}  # обучений на член (H31 — малых моделей)


def code_sha() -> str:
    """sha256 кода обучения: наш `panel.py`, `members.py` и закрытые модули, через которые считается шаг (только чтение)."""
    h = hashlib.sha256()
    for p in (HERE / "panel.py", HERE / "members.py", Path(eng.__file__), Path(core.__file__), Path(c2core.__file__), Path(f3.__file__), Path(data.__file__)):
        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode())
    return h.hexdigest()


def key_of(member: str, seed: int, Y: int, dsha: str, code: str | None = None) -> str:
    cfg = json.dumps({"member": member, "seed": seed, "year": Y, "params": M.params(member, seed, Y), "bag": M.BAG_FRAC, "thin": M.THIN}, sort_keys=True, default=str)
    return hashlib.sha256(f"{cfg}|{code or code_sha()}|{dsha}".encode()).hexdigest()


def path_of(member: str, seed: int, Y: int, key: str, ext: str = "parquet", out: Path = OUT) -> Path:
    return Path(out) / f"{member}.h22.s{seed}.y{Y}.{key[:12]}.{ext}"


def have(member: str, seed: int, Y: int, key: str, out: Path = OUT) -> bool:
    return path_of(member, seed, Y, key, "parquet", out).exists() and path_of(member, seed, Y, key, "json", out).exists()


def save(res: dict, key: str, dsha: str, code: str, out: Path = OUT) -> None:
    """Атомарная запись шага: parquet прогнозов и json метаданных с ключом; существующий файл с тем же ключом не перезаписывается."""
    m = res["meta"]
    pq, js = path_of(m["member"], m["seed"], m["year"], key, "parquet", out), path_of(m["member"], m["seed"], m["year"], key, "json", out)
    if pq.exists() or js.exists():
        raise FileExistsError(f"ряд уже записан, перезапись отказана: {pq.name}")
    Path(out).mkdir(parents=True, exist_ok=True)
    res["test"].to_parquet(pq.with_suffix(".tmp"))
    os.replace(pq.with_suffix(".tmp"), pq)
    js.write_text(json.dumps({**m, "key": key, "code_sha": code, "data_sha": dsha}, indent=1, ensure_ascii=False))


def run_member(member: str, root, budget_s: float, out: Path = OUT, matrix=None) -> tuple:
    """Обучает недостающие шаги члена, пока не вышел бюджет; (готово шагов, всего шагов, секунд). `matrix` — (pr, X, y, cols) для тестов."""
    t0, pr_X = time.time(), matrix or panel.build_matrix(root)
    dsha, code, done, last = panel.data_sha(root), code_sha(), 0, 0.0
    for seed in M.SEEDS:
        for Y in M.YEARS:
            key = key_of(member, seed, Y, dsha, code)
            if have(member, seed, Y, key, out):
                done += 1
                continue
            if time.time() - t0 + last > budget_s:
                continue
            t1 = time.time()
            save(M.fit_step(member, *pr_X[:3], Y, seed), key, dsha, code, out)
            last, done = time.time() - t1, done + 1
            print(f"{member} seed={seed} year={Y} готов за {last:.0f} с", flush=True)
    return done, len(M.SEEDS) * len(M.YEARS), time.time() - t0


def load_member(member: str, root, out: Path = OUT) -> tuple:
    """(кадры по зёрнам {seed: DataFrame date, ticker, rv, f}, мета шагов); нет шага с текущим ключом — отказ."""
    dsha, code, frames, metas = panel.data_sha(root), code_sha(), {}, []
    for seed in M.SEEDS:
        parts = []
        for Y in M.YEARS:
            key = key_of(member, seed, Y, dsha, code)
            if not have(member, seed, Y, key, out):
                raise SystemExit(f"отказ: нет шага {member} seed={seed} год {Y} с текущим ключом (код/входы/конфигурация) — обучить командой --fit {member}")
            parts.append(pd.read_parquet(path_of(member, seed, Y, key, "parquet", out)))
            metas.append(json.loads(path_of(member, seed, Y, key, "json", out).read_text()))
        frames[seed] = pd.concat(parts, ignore_index=True)
        if frames[seed]["date"].max() > panel.CUT:
            raise SystemExit(f"отказ: ряд {member} seed={seed} содержит дату позже {panel.CUT.date()}")
    return frames, metas


def status(root, out: Path = OUT) -> list:
    """Строки состояния по членам: готово моделей / нужно, устаревшие файлы, число деревьев, секунд."""
    dsha, code, rows = panel.data_sha(root), code_sha(), []
    for mem in M.MEMBERS:
        ok = [json.loads(path_of(mem, s, Y, key_of(mem, s, Y, dsha, code), "json", out).read_text()) for s in M.SEEDS for Y in M.YEARS
              if have(mem, s, Y, key_of(mem, s, Y, dsha, code), out)]
        stale = len(list(Path(out).glob(f"{mem}.h22.s*.json"))) - len(ok)
        rows.append({"member": mem, "models_done": sum(m["n_models"] for m in ok), "models_total": TOTAL[mem], "stale_files": stale, "wall_s": round(sum(m["wall_s"] for m in ok), 1),
                     "n_trees_mean": round(float(sum(sum(m["n_trees"]) for m in ok) / max(1, sum(m["n_models"] for m in ok))), 1)})
    return rows
