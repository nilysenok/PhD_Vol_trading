"""Ряды обучений по (ступень, член, год, зерно, b): ключ (Д5) = хэш кода обучения, входов (панель, матрица ступени) и полной конфигурации, включая ограничения LightGBM; запись атомарна; готовый файл
не перезаписывается; возобновление — готовые пропускаются. Обучение — `train.fit_one`, матрица — действующая (`panel.build_matrix`, 234 столбца; у контроля H22-71K внешний блок сдвинут).

Файл: `<ступень>.<член>.y<год>.s<зерно>.b<NN>.<ключ12>.npy` (сырой ln-прогноз теста шага) и `.json` (мета). Процесс k из n берёт задания с номером ≡ k (mod n); порядок заданий детерминирован.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from models_v2.gl3v.lgbm_h22bag import define as DB, store as SB
from models_v2.gl3v.lgbm_h22ic import define as D, train
from models_v2.gl3v.lgbm_h22n import panel
from models_v2.gl3v.lgbm_h22s import matrix as M

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "data/regen/gl3v_lgbm/h22ic"
HERE = Path(__file__).resolve().parent
PER_STAGE = len(DB.MEMBERS) * len(DB.YEARS) * len(DB.SEEDS) * len(D.BS)  # 270
TOTAL = len(D.STAGES) * PER_STAGE  # 540
PER_CONTROL = len(DB.YEARS) * len(DB.SEEDS)  # 15


def code_sha() -> str:
    """sha256 кода обучения: замыкание `lgbm_h22bag.store.code_sha` (схема члена, панель, закрытые модули шага) + define.py и train.py этого листа."""
    h = hashlib.sha256(SB.code_sha().encode())
    for p in (HERE / "define.py", HERE / "train.py"):
        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode())
    return h.hexdigest()


def key_of(stage: str, member: str, Y: int, seed: int, b: int, dsha: str, msha: str, code: str, cons: str = "") -> str:
    """cons — ограничения ступени, записанные текстом (`cons_of`): подмена любого входа, в том числе ограничения, даёт промах кэша."""
    from models_v2.gl3v.lgbm_h22t import reglam
    from models_v2.gl3v.t3c3 import fit as f3
    spec = f3.noes_spec()
    cfg = {"stage": stage, "member": member, "year": Y, "seed": seed, "b": b, "frac": DB.FRAC, "gen": DB.gen_seed(b, seed), "cons": cons,
           "params": reglam.base_params(spec, seed, Y, spec["ntrees"][0])}
    return hashlib.sha256(f"{json.dumps(cfg, sort_keys=True, default=str)}|{code}|{dsha}|{msha}".encode()).hexdigest()


def cons_of(stage: str, member: str, cols: list) -> str:
    mono, over = D.fit_args(stage, member, cols)
    return json.dumps({"mono7": mono, **over}, sort_keys=True)


def path_of(stage: str, member: str, Y: int, seed: int, b: int, key: str, ext: str, out: Path = OUT) -> Path:
    return Path(out) / f"{stage}.{member}.y{Y}.s{seed}.b{b:02d}.{key[:12]}.{ext}"


def have(stage, member, Y, seed, b, key, out: Path = OUT) -> bool:
    return path_of(stage, member, Y, seed, b, key, "npy", out).exists() and path_of(stage, member, Y, seed, b, key, "json", out).exists()


def save(stage: str, res: dict, key: str, extra: dict, out: Path = OUT) -> None:
    """Атомарная запись; существующий файл с тем же ключом не перезаписывается."""
    m = res["meta"]
    a, j = (path_of(stage, m["member"], m["year"], m["seed"], m["b"], key, e, out) for e in ("npy", "json"))
    if a.exists() or j.exists():
        raise FileExistsError(f"ряд уже записан, перезапись отказана: {a.name}")
    Path(out).mkdir(parents=True, exist_ok=True)
    tmp = a.with_name(a.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, res["raw"])
    os.replace(tmp, a)
    j.write_text(json.dumps({**m, "stage": stage, "key": key, **extra}, indent=1, ensure_ascii=False))


def jobs(stages=D.STAGES, years=DB.YEARS, seeds=DB.SEEDS) -> list:
    """Детерминированный список заданий (ступень, член, год, зерно, b)."""
    return [(st, m, Y, s, b) for st in stages for Y in years for s in seeds for b in D.BS_OF[st] for m in D.MEMBERS[st]]


class Mats:
    """Матрицы ступеней по требованию: (pr, X, y, cols, msha). Базовая матрица строится один раз; у контроля со сдвигом — копия с внешним блоком на SHIFT сессий раньше."""

    def __init__(self, root, build=None):
        self.root, self.cache, self.build, self.base = root, {}, build or panel.build_matrix, None

    def get(self, stage: str) -> tuple:
        if stage not in self.cache:
            if self.base is None:
                self.base = self.build(self.root)
            pr, X, y, cols = self.base
            if D.shifted(stage):
                X = D.shift_external(X, pr["date"].to_numpy("datetime64[ns]"), cols)
            self.cache[stage] = (pr, X, y, cols, M.matrix_sha(X, y, cols))
        return self.cache[stage]


def run(root, worker: int, workers: int, budget_s: float, out: Path = OUT, mats: Mats | None = None, stages=D.STAGES) -> tuple:
    """Обучает недостающие задания этого процесса в пределах бюджета; (готово из своих, всего своих, секунд)."""
    t0, mats = time.time(), mats or Mats(root)
    dsha, code, last, done = panel.data_sha(root), code_sha(), 0.0, 0
    mine = [j for i, j in enumerate(jobs(stages)) if i % workers == worker]
    for stage, member, Y, seed, b in mine:
        pr, X, y, cols, msha = mats.get(stage)
        key = key_of(stage, member, Y, seed, b, dsha, msha, code, cons_of(stage, member, cols))
        if have(stage, member, Y, seed, b, key, out):
            done += 1
            continue
        if time.time() - t0 + last > budget_s:
            continue
        t1 = time.time()
        save(stage, train.fit_one(stage, member, pr, X, y, cols, Y, seed, b), key, {"code_sha": code, "data_sha": dsha, "matrix_sha": msha, "rows_sha": M.rows_sha(pr)}, out)
        last, done = time.time() - t1, done + 1
        print(f"{stage} {member} y{Y} s{seed} b{b:02d} готов за {last:.0f} с", flush=True)
    return done, len(mine), time.time() - t0


def load_raw(stage, member, Y, seed, b, dsha: str, msha: str, code: str, cons: str, out: Path = OUT) -> np.ndarray:
    key = key_of(stage, member, Y, seed, b, dsha, msha, code, cons)
    if not have(stage, member, Y, seed, b, key, out):
        raise SystemExit(f"отказ: нет ряда {stage} {member} y{Y} s{seed} b{b} с текущим ключом — обучить командой --fit")
    return np.load(path_of(stage, member, Y, seed, b, key, "npy", out))


def status(root, out: Path = OUT, mats: Mats | None = None, stages=D.STAGES) -> list:
    """Строки состояния по ступеням: готово / нужно, устаревшие файлы, секунд, максимумы t⁺ обучения и даты теста, число деревьев со смешением групп."""
    dsha, code, mats, rows = panel.data_sha(root), code_sha(), mats or Mats(root), []
    for st in stages:
        _, _, _, cols, msha = mats.get(st)
        ok = []
        for (_, m, Y, s, b) in jobs((st,)):
            k = key_of(st, m, Y, s, b, dsha, msha, code, cons_of(st, m, cols))
            if have(st, m, Y, s, b, k, out):
                ok.append(json.loads(path_of(st, m, Y, s, b, k, "json", out).read_text()))
        stale = len(list(Path(out).glob(f"{st}.*.json"))) - len(ok) if Path(out).exists() else 0
        total = PER_STAGE if st in D.STAGES else PER_CONTROL
        rows.append({"stage": st, "models_done": len(ok), "models_total": total, "stale_files": stale, "wall_s": round(sum(m["wall_s"] for m in ok), 1),
                     "max_tp_fit": max((m["max_tp_fit"] for m in ok), default="—"), "max_date_test": max((m["max_date_test"] for m in ok), default="—"),
                     "trees_mixed": sum(m["trees_mixed"] for m in ok), "trees_total": sum(m["n_trees"] for m in ok)})
    return rows
