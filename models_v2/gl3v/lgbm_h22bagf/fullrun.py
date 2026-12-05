"""Обучения шагов full (2021–2025) внутри ворот: та же функция, что у dev (`lgbm_h22bag.train.fit_one`: схема `lgbm_irao.probe.fit_model`, прореживание `define.drop_rows`), ключи и запись — `lgbm_h22bag.store`.

Возобновляемо: каждая модель пишется атомарно сразу после обучения, готовые (файл с текущим ключом) пропускаются; повторный запуск продолжает. Параллельно — процессы `fork` (матрица наследуется,
`n_jobs` модели = 1; в родителе LightGBM не запускается). Порядок заданий детерминирован и на результат не влияет (у каждой модели свои набор строк и зерно).
"""
from __future__ import annotations

import multiprocessing as mp
import time
from pathlib import Path

from models_v2.gl3v.lgbm_h22bag import store, train
from models_v2.gl3v.lgbm_h22bagf import members

_CTX: dict = {}


def _work(job: tuple) -> tuple:
    member, Y, seed, b = job
    pr, X, y, cols = _CTX["matrix"]
    return job, train.fit_one(member, pr, X, y, cols, Y, seed, b, _CTX["cut"])


def run(matrix: tuple, years, workers: int, dsha: str, code: str, out: Path, cut, say=print, only: list | None = None) -> tuple:
    """Обучает недостающие модели шагов `years` (или только заданий `only`); (готово, всего заданий, секунд). Перед обучением — проверка прореживания блоками по датам для каждого задания."""
    t0, jobs = time.time(), [j for j in store.jobs(years=years) if only is None or j in only]
    todo, total = [j for j in jobs if not store.have(*j, store.key_of(*j, dsha, code), out)], len(jobs)
    for member, Y, seed, b in todo:
        members.check_thinning(matrix[0], Y, seed, b)
    _CTX.update(matrix=matrix, cut=cut)
    done = total - len(todo)

    def keep(job: tuple, res: dict) -> None:
        nonlocal done
        store.save(res, store.key_of(*job, dsha, code), dsha, code, out)
        done += 1
        say(f"{job[0]} y{job[1]} s{job[2]} b{job[3]:02d} готов за {res['meta']['wall_s']:.0f} с ({done}/{total})")

    if workers > 1 and len(todo) > 1:
        with mp.get_context("fork").Pool(min(workers, len(todo))) as pool:
            for job, res in pool.imap_unordered(_work, todo, chunksize=1):
                keep(job, res)
    else:
        for job in todo:
            keep(*_work(job))
    return done, total, time.time() - t0
