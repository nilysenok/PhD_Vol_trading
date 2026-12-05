"""Ряды обучений по (член, год, зерно, b): ключ (Д5) = хэш кода обучения, входов и полной конфигурации; запись атомарна; готовый файл не перезаписывается; возобновление — готовые пропускаются.

Файл: `<член>.y<год>.s<зерно>.b<NN>.<ключ12>.npy` (сырой ln-прогноз теста шага) и `.json` (мета). Смена кода, входов или конфигурации даёт промах кэша (старый файл остаётся и в статусе «устарел»).
Работа делится между процессами: процесс k из n берёт задания с номером ≡ k (mod n); порядок заданий детерминирован.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h22bag import define as D, train
from models_v2.gl3v.lgbm_h22n import panel
from models_v2.gl3v.lgbm_irao import probe as P
from models_v2.gl3v.t3 import core, eng

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "data/regen/gl3v_lgbm/h22bag"
HERE = Path(__file__).resolve().parent
TOTAL = len(D.MEMBERS) * len(D.YEARS) * len(D.SEEDS) * D.B  # 480


def code_sha() -> str:
    """sha256 кода обучения: define.py, train.py, схема шага (`lgbm_irao.probe`, `lgbm_h22t.reglam`), панель и закрытые модули шага."""
    from models_v2.gl3v.lgbm_h22t import reglam
    from models_v2.gl3v.t3c3 import fit as f3
    from models_v2.gl3v.t3c7 import fit as f7
    h = hashlib.sha256()
    for p in (HERE / "define.py", HERE / "train.py", Path(P.__file__), Path(reglam.__file__), Path(panel.__file__), Path(eng.__file__), Path(core.__file__), Path(f3.__file__), Path(f7.__file__), Path(data.__file__)):
        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode())
    return h.hexdigest()


def key_of(member: str, Y: int, seed: int, b: int, dsha: str, code: str) -> str:
    from models_v2.gl3v.lgbm_h22t import reglam
    from models_v2.gl3v.t3c3 import fit as f3
    spec = f3.noes_spec()
    cfg = {"member": member, "year": Y, "seed": seed, "b": b, "frac": D.FRAC, "B": D.B, "gen": D.gen_seed(b, seed), "mono": member == "MON",
           "params": reglam.base_params(spec, seed, Y, spec["ntrees"][0])}
    return hashlib.sha256(f"{json.dumps(cfg, sort_keys=True, default=str)}|{code}|{dsha}".encode()).hexdigest()


def path_of(member: str, Y: int, seed: int, b: int, key: str, ext: str, out: Path = OUT) -> Path:
    return Path(out) / f"{member}.y{Y}.s{seed}.b{b:02d}.{key[:12]}.{ext}"


def have(member: str, Y: int, seed: int, b: int, key: str, out: Path = OUT) -> bool:
    return path_of(member, Y, seed, b, key, "npy", out).exists() and path_of(member, Y, seed, b, key, "json", out).exists()


def save(res: dict, key: str, dsha: str, code: str, out: Path = OUT) -> None:
    """Атомарная запись; существующий файл с тем же ключом не перезаписывается."""
    m = res["meta"]
    a, j = (path_of(m["member"], m["year"], m["seed"], m["b"], key, e, out) for e in ("npy", "json"))
    if a.exists() or j.exists():
        raise FileExistsError(f"ряд уже записан, перезапись отказана: {a.name}")
    Path(out).mkdir(parents=True, exist_ok=True)
    tmp = a.with_name(a.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, res["raw"])
    os.replace(tmp, a)
    j.write_text(json.dumps({**m, "key": key, "code_sha": code, "data_sha": dsha}, indent=1, ensure_ascii=False))


def jobs(years=D.YEARS, seeds=D.SEEDS, members=D.MEMBERS, bs=range(1, D.B + 1)) -> list:
    """Детерминированный список заданий (член, год, зерно, b)."""
    return [(m, Y, s, b) for Y in years for s in seeds for b in bs for m in members]


def run(root, worker: int, workers: int, budget_s: float, out: Path = OUT, matrix=None, years=D.YEARS) -> tuple:
    """Обучает недостающие задания этого процесса в пределах бюджета; (готово из своих, всего своих, секунд). `matrix` — (pr, X, y, cols) (тесты); без него — панель dev."""
    t0, (pr, X, y, cols) = time.time(), matrix or panel.build_matrix(root)
    dsha, code, mine, done, last = panel.data_sha(root), code_sha(), [j for i, j in enumerate(jobs(years)) if i % workers == worker], 0, 0.0
    for member, Y, seed, b in mine:
        key = key_of(member, Y, seed, b, dsha, code)
        if have(member, Y, seed, b, key, out):
            done += 1
            continue
        if time.time() - t0 + last > budget_s:
            continue
        t1 = time.time()
        save(train.fit_one(member, pr, X, y, cols, Y, seed, b), key, dsha, code, out)
        last, done = time.time() - t1, done + 1
        print(f"{member} y{Y} s{seed} b{b:02d} готов за {last:.0f} с", flush=True)
    return done, len(mine), time.time() - t0


def load_raw(member: str, Y: int, seed: int, b: int, dsha: str, code: str, out: Path = OUT) -> np.ndarray:
    key = key_of(member, Y, seed, b, dsha, code)
    if not have(member, Y, seed, b, key, out):
        raise SystemExit(f"отказ: нет ряда {member} y{Y} s{seed} b{b} с текущим ключом — обучить командой --fit")
    return np.load(path_of(member, Y, seed, b, key, "npy", out))


def status(root, out: Path = OUT) -> list:
    """Строки состояния по членам: готово / нужно, устаревшие файлы, секунд, максимумы t⁺ обучения и даты теста."""
    dsha, code, rows = panel.data_sha(root), code_sha(), []
    for mem in D.MEMBERS:
        ok = [json.loads(path_of(mem, Y, s, b, key_of(mem, Y, s, b, dsha, code), "json", out).read_text()) for (m, Y, s, b) in jobs(members=(mem,))
              if have(mem, Y, s, b, key_of(mem, Y, s, b, dsha, code), out)]
        stale = len(list(Path(out).glob(f"{mem}.y*.json"))) - len(ok) if Path(out).exists() else 0
        rows.append({"member": mem, "models_done": len(ok), "models_total": TOTAL // len(D.MEMBERS), "stale_files": stale, "wall_s": round(sum(m["wall_s"] for m in ok), 1),
                     "max_tp_fit": max((m["max_tp_fit"] for m in ok), default="—"), "max_date_test": max((m["max_date_test"] for m in ok), default="—")})
    return rows
