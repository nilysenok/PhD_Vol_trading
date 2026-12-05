"""Ряды обучений по (ступень, член, год, зерно, b): ключ (Д5) = хэш кода обучения, входов (панель, матрица ступени) и полной конфигурации, включая параметры ступени; запись атомарна; готовый файл
не перезаписывается; возобновление — готовые пропускаются. Обучение — `train.fit_one`; матрица H22-90 — действующая (`panel.build_matrix`, 234), H22-91 — `lgbm_h22s.matrix.build(root, "H22-63")` (23).

Файл: `<ступень>.<член>.y<год>.s<зерно>.b<NN>.<ключ12>.npy` (сырой ln-прогноз теста шага) и `.json` (мета). Процесс k из n берёт задания с номером ≡ k (mod n); порядок заданий детерминирован
(`define.FIT_ORDER`: H22-91 первой).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from models_v2.gl3v.lgbm_h22bag import define as DB, store as SB
from models_v2.gl3v.lgbm_h22n import panel
from models_v2.gl3v.lgbm_h22r import define as D, train
from models_v2.gl3v.lgbm_h22s import matrix as M

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "data/regen/gl3v_lgbm/h22r"
HERE = Path(__file__).resolve().parent
PER_STAGE = len(D.MEMBERS) * len(DB.YEARS) * len(DB.SEEDS) * len(D.BS)  # 270
TOTAL = len(D.STAGES) * PER_STAGE  # 540


def code_sha() -> str:
    """sha256 кода обучения: замыкание `lgbm_h22bag.store.code_sha` (схема члена, панель, закрытые модули шага) + define.py и train.py этого листа."""
    h = hashlib.sha256(SB.code_sha().encode())
    for p in (HERE / "define.py", HERE / "train.py"):
        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode())
    return h.hexdigest()


def cons_of(stage: str, member: str) -> str:
    """Параметры ступени текстом (входят в ключ): подмена любого — промах кэша."""
    mono, over = D.fit_args(stage, member)
    return json.dumps({"mono7": mono, **over}, sort_keys=True)


def key_of(stage: str, member: str, Y: int, seed: int, b: int, dsha: str, msha: str, code: str, cons: str = "") -> str:
    from models_v2.gl3v.lgbm_h22t import reglam
    from models_v2.gl3v.t3c3 import fit as f3
    spec = f3.noes_spec()
    cfg = {"stage": stage, "member": member, "year": Y, "seed": seed, "b": b, "frac": DB.FRAC, "gen": DB.gen_seed(b, seed), "cons": cons,
           "params": reglam.base_params(spec, seed, Y, spec["ntrees"][0])}
    return hashlib.sha256(f"{json.dumps(cfg, sort_keys=True, default=str)}|{code}|{dsha}|{msha}".encode()).hexdigest()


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


def jobs(stages=D.FIT_ORDER, years=DB.YEARS, seeds=DB.SEEDS) -> list:
    """Детерминированный список заданий (ступень, член, год, зерно, b)."""
    return [(st, m, Y, s, b) for st in stages for Y in years for s in seeds for b in D.BS for m in D.MEMBERS]


def build_stage(root, stage: str) -> tuple:
    return panel.build_matrix(root) if D.MATRIX[stage] == "ID" else M.build(root, D.MATRIX[stage])


class Mats:
    """Матрицы ступеней по требованию: (pr, X, y, cols, msha)."""

    def __init__(self, root, build=None):
        self.root, self.cache, self.build = root, {}, build or build_stage

    def get(self, stage: str) -> tuple:
        if stage not in self.cache:
            pr, X, y, cols = self.build(self.root, stage)
            self.cache[stage] = (pr, X, y, cols, M.matrix_sha(X, y, cols))
        return self.cache[stage]


def run(root, worker: int, workers: int, budget_s: float, out: Path = OUT, mats: Mats | None = None, stages=D.FIT_ORDER) -> tuple:
    """Обучает недостающие задания этого процесса в пределах бюджета; (готово из своих, всего своих, секунд)."""
    t0, mats = time.time(), mats or Mats(root)
    dsha, code, last, done = panel.data_sha(root), code_sha(), 0.0, 0
    mine = [j for i, j in enumerate(jobs(stages)) if i % workers == worker]
    for stage, member, Y, seed, b in mine:
        pr, X, y, cols, msha = mats.get(stage)
        key = key_of(stage, member, Y, seed, b, dsha, msha, code, cons_of(stage, member))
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


def load_raw(stage, member, Y, seed, b, dsha: str, msha: str, code: str, out: Path = OUT) -> np.ndarray:
    key = key_of(stage, member, Y, seed, b, dsha, msha, code, cons_of(stage, member))
    if not have(stage, member, Y, seed, b, key, out):
        raise SystemExit(f"отказ: нет ряда {stage} {member} y{Y} s{seed} b{b} с текущим ключом — обучить командой --fit")
    return np.load(path_of(stage, member, Y, seed, b, key, "npy", out))


def load_meta(stage, member, Y, seed, b, dsha: str, msha: str, code: str, out: Path = OUT) -> dict:
    key = key_of(stage, member, Y, seed, b, dsha, msha, code, cons_of(stage, member))
    return json.loads(path_of(stage, member, Y, seed, b, key, "json", out).read_text())


def status(root, out: Path = OUT, mats: Mats | None = None, stages=D.STAGES) -> list:
    """Строки состояния по ступеням: готово / нужно, устаревшие файлы, секунд, максимумы t⁺ обучения и даты теста, деревьев, линейных листьев."""
    dsha, code, mats, rows = panel.data_sha(root), code_sha(), mats or Mats(root), []
    for st in stages:
        msha, ok = mats.get(st)[4], []
        for (_, m, Y, s, b) in jobs((st,)):
            k = key_of(st, m, Y, s, b, dsha, msha, code, cons_of(st, m))
            if have(st, m, Y, s, b, k, out):
                ok.append(json.loads(path_of(st, m, Y, s, b, k, "json", out).read_text()))
        stale = len(list(Path(out).glob(f"{st}.*.json"))) - len(ok) if Path(out).exists() else 0
        rows.append({"stage": st, "models_done": len(ok), "models_total": PER_STAGE, "stale_files": stale, "wall_s": round(sum(m["wall_s"] for m in ok), 1),
                     "max_tp_fit": max((m["max_tp_fit"] for m in ok), default="—"), "max_date_test": max((m["max_date_test"] for m in ok), default="—"),
                     "trees_total": sum(m["n_trees"] for m in ok), "lin_leaves": sum(m["lin_leaves"] for m in ok)})
    return rows
