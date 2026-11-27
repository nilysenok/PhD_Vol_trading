"""Р1-C: правило приёмки «лучшая эпоха = 1 ≤ 5 %» и аудит кэша нейросетей M7 (только чтение кэша; обучения нет).

Кэш — `data/regen/gl3v/M7/cache/{arch}_{TICKER}_h{h}_{Y}.parquet`: один файл = одно обучение (бумага × h × шаг Y) на 3 зёрна; столбцы
`best{seed}` (лучшая эпоха с 1), `epochs{seed}`, `n_train`, `n_val` одинаковы во всех строках файла.
"""
from __future__ import annotations

import contextlib
import io
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..m7 import spec

SEEDS = spec.SEEDS
LIMIT = 0.05   # карточка M7, разд. 3: доля нейросетевых шагов без сходимости (ранняя остановка на эпохе 1) ≤ 5 %
DEV_STEPS = tuple(range(2017, 2022))
ALL_STEPS = tuple(range(2017, 2027))


def cache_table() -> pd.DataFrame:
    """Одна строка на файл кэша: arch, tk, h, Y, best/epochs по зёрнам, n_train, n_val, число строк прогноза, первая и последняя дата."""
    rows = []
    for p in sorted((spec.OUT / "cache").glob("*.parquet")):
        arch, tk, h, Y = p.stem.split("_")
        c = pd.read_parquet(p, columns=["date", "n_train", "n_val"] + [f"{k}{s}" for k in ("best", "epochs") for s in SEEDS])
        r = {"arch": arch, "tk": tk, "h": int(h[1:]), "Y": int(Y), "n_train": int(c["n_train"].iloc[0]), "n_val": int(c["n_val"].iloc[0]),
             "n_te": len(c), "first": c["date"].min(), "last": c["date"].max()}
        r |= {f"{k}{s}": int(c[f"{k}{s}"].iloc[0]) for k in ("best", "epochs") for s in SEEDS}
        rows.append(r)
    return pd.DataFrame(rows)


def shares(c: pd.DataFrame) -> dict:
    """Три прочтения «шаг без сходимости» (карточка не уточняет): зерно (best = 1), все три зерна, хотя бы одно зерно."""
    b = c[[f"best{s}" for s in SEEDS]].to_numpy() == 1
    return {"n_train": len(c), "seed": float(b.mean()), "all3": float(b.all(axis=1).mean()), "any": float(b.any(axis=1).mean())}


def acceptance(c: pd.DataFrame) -> pd.DataFrame:
    """Доли по arch для двух окон (dev 2017–2021 — окно правила приёмки; все шаги 2017–2026) и по h в dev; признак «≤ 5 %» по каждому прочтению."""
    rows = []
    for arch in sorted(c["arch"].unique()):
        for lab, steps, hs in (("dev 2017–2021", DEV_STEPS, (1, 5, 22)), ("все шаги 2017–2026", ALL_STEPS, (1, 5, 22))):
            sub = c[(c["arch"] == arch) & c["Y"].isin(steps)]
            rows.append({"arch": arch, "окно": lab, "h": "все", **shares(sub)})
            if lab.startswith("dev"):
                rows += [{"arch": arch, "окно": lab, "h": h, **shares(sub[sub["h"] == h])} for h in hs]
    t = pd.DataFrame(rows)
    for k in ("seed", "all3", "any"):
        t[f"{k} ≤ 5 %"] = np.where(t[k] <= LIMIT, "да", "нет")
    return t


def by_step(c: pd.DataFrame) -> pd.DataFrame:
    rows = [{"arch": a, "Y": Y, **shares(g)} for (a, Y), g in c.groupby(["arch", "Y"])]
    return pd.DataFrame(rows)


def consistency(c: pd.DataFrame, panel: pd.DataFrame) -> dict:
    """Пересчёт ключей кэша без обучения: n_train, n_val, число и даты строк прогноза сверяются с `nn.split` по текущей панели; эпохи ≤ spec.EPOCHS."""
    from ..m7 import nn
    bad = {"n_train": 0, "n_val": 0, "n_te": 0, "dates": 0}
    g_of = {tk: panel[panel["ticker"] == tk].sort_values("date").reset_index(drop=True) for tk in panel["ticker"].unique()}
    for r in c.itertuples():
        g = g_of[r.tk]
        tr, va, te = nn.split(g, r.h, r.Y)
        bad["n_train"] += len(tr) != r.n_train
        bad["n_val"] += len(va) != r.n_val
        bad["n_te"] += len(te) != r.n_te
        d = g["date"].to_numpy()[te]
        bad["dates"] += len(d) == 0 or d.min() != np.datetime64(r.first) or d.max() != np.datetime64(r.last)
    ep = c[[f"epochs{s}" for s in SEEDS]].to_numpy()
    return {"files": len(c), **{f"расхождений {k}": int(v) for k, v in bad.items()}, "макс. эпох": int(ep.max()), "EPOCHS кода": spec.EPOCHS,
            "файлов с эпохами > EPOCHS": int((ep.max(axis=1) > spec.EPOCHS).sum())}


def repro_cache_key() -> dict:
    """Воспроизведение дефекта: ключ кэша `run.cache_path` — только имя файла. Настоящий `run.run_nn` на временном каталоге с заглушкой
    `nn.run_step` (обучения нет): после смены `spec.EPOCHS` 50 → 100 (меняет и параметры, и `params_sha`) второй запуск берёт старый файл.
    Боевой кэш, nn.py и ряды не затрагиваются; `guard` отключён (он сверяет code_sha реестра, не ключ кэша)."""
    from models_v2.gl3v.common import data as D

    from ..m7 import nn, run
    calls: list = []

    def fake(g, h, Y, arch):
        calls.append((arch, h, Y, spec.EPOCHS))
        return pd.DataFrame({"date": [pd.Timestamp(f"{Y}-01-02")], "ticker": g["ticker"].iloc[0], "marker": spec.EPOCHS, "sec": [0.0],
                             **{f"epochs{s}": [1] for s in SEEDS}})
    panel = pd.DataFrame({"date": pd.to_datetime(["2019-01-02"]), "ticker": ["AAA"]})
    old = (run.CACHE, run.guard, D.load, nn.run_step, spec.EPOCHS)
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        try:
            run.CACHE, run.guard, D.load, nn.run_step = Path(tmp), (lambda *a: None), (lambda sc: panel), fake
            spec.EPOCHS = 50
            p50, path50 = spec.params_sha("LSTM", "dev"), run.cache_path("lstm", "AAA", 1, 2019)
            run.run_nn(range(2019, 2020), ["lstm"], ["AAA"])
            n1 = len(calls)
            spec.EPOCHS = 100
            p100, path100 = spec.params_sha("LSTM", "dev"), run.cache_path("lstm", "AAA", 1, 2019)
            run.run_nn(range(2019, 2020), ["lstm"], ["AAA"])
            marker = int(pd.read_parquet(path100)["marker"].iloc[0])
        finally:
            run.CACHE, run.guard, D.load, nn.run_step, spec.EPOCHS = old
    return {"запусков обучения при EPOCHS = 50": n1, "новых запусков после EPOCHS = 100": len(calls) - n1, "путь кэша совпал": path50.name == path100.name,
            "params_sha совпал": p50 == p100, "EPOCHS в файле, который взят после смены": marker}
