"""Сквозной ход: известный ответ (граница 2017) → итоговая модель по 2018 → прогноз строк 2019 года → замороженные слои. `dry` — без целей 2019 года и без потерь; `opening` — с оценкой (после замка).

Все функции принимают готовый `prep` загрузчика (спецификация, пары, матрица, ln y, якоря) и замороженные слои: тесты подают синтетику того же вида, настоящий запуск — `data.load_prep`.
"""
from __future__ import annotations

import dataclasses
import hashlib
import time

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_nht import chain, guard
from models_v2.gl3v.lgbm_nht6 import data, gate, known, run, spec


class Refusal(Exception):
    """Отказ в ходе расчёта (после замка замок остаётся)."""


def _files(paths: dict | None) -> dict:
    return {k: paths[k] for k in ("common_path", "run_path") if paths and k in paths}


def _n_test(n_test: int | None) -> int | None:
    return n_test if n_test is not None else spec.N_TEST


def known_answer(prep: tuple, fz: dict, log: list, paths: dict | None = None) -> dict:
    """Граница 31.12.2017 тем же кодом: ряд валидации 2018 и строки 2019 года круга 3; допуск 1e-12 по ln. `paths` — подмена файлов (тесты)."""
    paths = paths or {}
    D = data.assemble(prep, spec.KNOWN_END, False, log, **_files(paths))
    mods, ns, design = run.train_seeds(D, spec.KNOWN_END)
    v, t = known.val18(D, mods, design, paths.get("val18")), known.t19_rows(run.final_frames(D, mods, design, fz), paths.get("t19"))
    return {"n_train_by_2017": ns, "val18": v, "t19_rows": t, "ok": known.ok(v) and known.ok(t)}


def final_model(prep: tuple, fz: dict, log: list, reveal: bool, paths: dict | None = None) -> dict:
    """Итоговая модель по 2018: кадры 2019 года (цели NaN при reveal=False), число обучающих строк, sha-независимые сведения."""
    D = data.assemble(prep, spec.TRAIN_END, reveal, log, **_files(paths))
    mods, ns, design = run.train_seeds(D, spec.TRAIN_END)
    Dr = dataclasses.replace(D, pr=D.pr.assign(y=D.opened_rv())) if reveal else D
    frames = run.final_frames(Dr, mods, design, fz)
    return {"frames": frames, "n_train_by_2018": ns, "train_max_tp": str(pd.to_datetime(D.pr.loc[run.train_idx(D.pr, spec.TRAIN_END), "tp"]).max().date())}


def dry(prep: tuple, fz: dict, log: list, paths: dict | None = None) -> dict:
    """`--t19 --dry`: всё до границы оценки; потерь 2019 года нет, замка нет. Возвращает сводку (без значений целей)."""
    t0 = time.time()
    ka = known_answer(prep, fz, log, paths)
    fm = final_model(prep, fz, log, False, paths)
    fr = fm["frames"]
    if any(f["rv"].notna().any() for f in fr):
        raise Refusal("dry: в кадрах 2019 года есть цели")
    if spec.N_TEST is not None and any(len(f) != spec.N_TEST for f in fr):
        raise Refusal(f"строк 2019 года {[len(f) for f in fr]}, ожидалось {spec.N_TEST}")
    st = {s: {"c": float(f["c"].iloc[0]), "w": float(f["w"].iloc[0]), "ln_f_mean": float(np.log(f["f"]).mean()), "ln_G_mean": float(np.log(f["G"]).mean())} for s, f in zip(spec.SEEDS, fr)}
    return {"mode": "dry", "rows_2019": [len(f) for f in fr], "n_train_by_2018": fm["n_train_by_2018"], "train_max_tp": fm["train_max_tp"], "known": ka, "frozen_and_forecast_stats": st,
            "targets_2019_kept_after_loader": False, "losses_2019_computed": False, "lock": False, "seconds": round(time.time() - t0, 1), "written": time.strftime("%Y-%m-%d %H:%M:%S")}


def opening(prep: tuple, fz: dict, log: list, P: gate.Paths, sha: str, paths: dict | None = None) -> dict:
    """`--t19` после замка: известный ответ → итоговая модель по 2018 → оценка 2019 года; пишет ряд, журнал открытий и результат."""
    t0 = time.time()
    ka = known_answer(prep, fz, log, paths)
    if not ka["ok"]:
        raise Refusal("известный ответ (граница 2017) не воспроизведён; результат не записан; замок оставлен")
    fm = final_model(prep, fz, log, True, paths)
    fr = fm["frames"]
    if spec.N_TEST is not None and any(len(f) != spec.N_TEST for f in fr):
        raise Refusal(f"строк 2019 года {[len(f) for f in fr]}, ожидалось {spec.N_TEST}")
    g = chain.m17(fr, "G")
    guard.log_opening(P.openings, spec.GATE_ID, g)
    ser = pd.concat([f[["date", "ticker", "tp", "rv", "f", "G"]].rename(columns={"f": "F"}).assign(seed=s) for s, f in zip(spec.SEEDS, fr)], ignore_index=True)
    ser.to_parquet(P.series, index=False)
    res = {"candidate": spec.GATE_ID, "m17_t19_G": g, "m17_t19_F_kl1": chain.m17(fr, "F_kl1"), "m17_t19_raw": chain.m17(fr, "f"), "rows": int(len(fr[0])),
           "n_train_by_2017": ka["n_train_by_2017"], "n_train_by_2018": fm["n_train_by_2018"], "frozen": {s: [float(f["c"].iloc[0]), float(f["w"].iloc[0])] for s, f in zip(spec.SEEDS, fr)},
           "known_ok": ka["ok"], "code_sha256": sha, "series_sha256": hashlib.sha256(P.series.read_bytes()).hexdigest(), "reads": log, "seconds": round(time.time() - t0, 1), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    gate.write_json(P.result, res)
    return res
