"""Ряды обучений В21-CLOCK по (ступень, член, год, зерно, b): ключ (Д5) = хэш кода обучения, входов (панель, матрица ступени) и полной конфигурации; запись атомарна; готовое не перезаписывается;
возобновление — готовые пропускаются. Функции хранения (`key_of`, `path_of`, `have`, `save`, `Mats`) и обучение одной модели (`lgbm_h22bag.train.fit_one`, схема H22-60) — импорт `lgbm_h22s.store`
и `lgbm_h22bag` без правок; здесь — состав заданий листа, ключ кода (с файлами листа) и цикл. Файл: `<ступень>.<член>.y<год>.s<зерно>.b<NN>.<ключ12>.npy|json` в `data/regen/gl3v_lgbm/h22k/clock/`.
Процесс k из n берёт задания с номером ≡ k (mod n); порядок заданий детерминирован.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from models_v2.gl3v.lgbm_h22bag import define as DB, train
from models_v2.gl3v.lgbm_h22k.clock import define as D, matrix as M
from models_v2.gl3v.lgbm_h22n import panel
from models_v2.gl3v.lgbm_h22s import store as ST

REPO = ST.REPO
OUT = REPO / "data/regen/gl3v_lgbm/h22k/clock"
HERE = Path(__file__).resolve().parent
ORDER = ("H22-80", "H22-81", "C80", "C81", "H22-82")  # быстрые ступени и контроли — раньше долгой
FAST, SLOW = ORDER[:4], ORDER[4:]
PER = len(DB.MEMBERS) * len(DB.YEARS) * len(DB.SEEDS)  # 30 на (ступень, b)
TOTAL = sum(PER * len(D.bs_of(s)) for s in ORDER)  # 870


def code_sha() -> str:
    """sha256 кода обучения: `lgbm_h22s.store.code_sha` (схема члена, панель, закрытые модули шага) + define.py и matrix.py этого листа."""
    h = hashlib.sha256(ST.code_sha().encode())
    for p in (HERE / "define.py", HERE / "matrix.py"):
        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode())
    return h.hexdigest()


def jobs(stages=ORDER) -> list:
    """Детерминированный список заданий (ступень, член, год, зерно, b)."""
    return [(st, m, Y, s, b) for st in stages for Y in DB.YEARS for s in DB.SEEDS for b in D.bs_of(st) for m in DB.MEMBERS]


class Mats(ST.Mats):
    """Матрицы ступеней по требованию (сборка — `matrix.build`)."""

    def __init__(self, root, build=None):
        super().__init__(root, build or M.build)


def run(root, worker: int, workers: int, budget_s: float, out: Path = OUT, mats: Mats | None = None, stages=ORDER) -> tuple:
    """Обучает недостающие задания этого процесса в пределах бюджета; (готово из своих, всего своих, секунд)."""
    t0, mats = time.time(), mats or Mats(root)
    dsha, code, last, done = panel.data_sha(root), code_sha(), 0.0, 0
    mine = [j for i, j in enumerate(jobs(stages)) if i % workers == worker]
    for stage, member, Y, seed, b in mine:
        pr, X, y, cols, msha = mats.get(stage)
        key = ST.key_of(stage, member, Y, seed, b, dsha, msha, code)
        if ST.have(stage, member, Y, seed, b, key, out):
            done += 1
            continue
        if time.time() - t0 + last > budget_s:
            continue
        t1 = time.time()
        ST.save(stage, train.fit_one(member, pr, X, y, cols, Y, seed, b), key, {"code_sha": code, "data_sha": dsha, "matrix_sha": msha, "rows_sha": M.rows_sha(pr), "n_inputs": len(cols)}, out)
        last, done = time.time() - t1, done + 1
        print(f"{stage} {member} y{Y} s{seed} b{b:02d} готов за {last:.0f} с", flush=True)
    return done, len(mine), time.time() - t0


def load_raw(stage, member, Y, seed, b, dsha: str, msha: str, code: str, out: Path = OUT):
    return ST.load_raw(stage, member, Y, seed, b, dsha, msha, code, out)


def status(root, out: Path = OUT, mats: Mats | None = None, stages=ORDER) -> list:
    """Строки состояния по ступеням: готово / нужно, устаревшие файлы, секунд, максимумы t⁺ обучения и даты теста."""
    dsha, code, mats, rows = panel.data_sha(root), code_sha(), mats or Mats(root), []
    for st in stages:
        msha, ok = mats.get(st)[4], []
        for (_, m, Y, s, b) in jobs((st,)):
            k = ST.key_of(st, m, Y, s, b, dsha, msha, code)
            if ST.have(st, m, Y, s, b, k, out):
                ok.append(json.loads(ST.path_of(st, m, Y, s, b, k, "json", out).read_text()))
        stale = len(list(Path(out).glob(f"{st}.*.json"))) - len(ok) if Path(out).exists() else 0
        rows.append({"stage": st, "models_done": len(ok), "models_total": PER * len(D.bs_of(st)), "stale_files": stale, "wall_s": round(sum(m["wall_s"] for m in ok), 1),
                     "max_tp_fit": max((m["max_tp_fit"] for m in ok), default="—"), "max_date_test": max((m["max_date_test"] for m in ok), default="—")})
    return rows
