"""Ряды по шагам (горизонт, зерно, год или якорь): ключ (Д5) = хэш кода листа и закрытых модулей шага, входов (панель, опора) и конфигурации; запись атомарна; готовый шаг пропускается.

Выход — `data/regen/gl3v_lgbm/nh/tik/<h1|h5|h22>/`. Файл: `T.h<h>.s<зерно>.y<год>.<ключ12>.parquet` + `.json`. Смена кода, опоры или входов даёт промах кэша.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_nhtik import opora

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "data/regen/gl3v_lgbm/nh/tik"
HERE = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
STEPS = {22: (2017, 2018, 2019, 2020, 2021), 5: (2017, 2019, 2021), 1: (2017, 2018, 2019, 2020, 2021)}
CUT = pd.Timestamp("2021-12-31")


def code_sha(extra: tuple = ()) -> str:
    """sha256 кода листа (shag, opora и модули по горизонту) и закрытых модулей шага."""
    from models_v2.gl3v.lgbm_h22t import reglam
    from models_v2.gl3v.lgbm_h5c import fit as h5fit
    h = hashlib.sha256()
    for p in (HERE / "shag.py", HERE / "opora.py", Path(reglam.__file__), Path(h5fit.__file__), *map(Path, extra)):
        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode())
    return h.hexdigest()


def opora_sha(h: int) -> str:
    return hashlib.sha256((opora.DIR / f"OPORA_h{h}.parquet").read_bytes()).hexdigest()


def key_of(h: int, seed: int, Y: int, dsha: str, code: str, init: bool = True) -> str:
    return hashlib.sha256(f"{h}|{seed}|{Y}|{int(init)}|{opora_sha(h) if init else ''}|{code}|{dsha}".encode()).hexdigest()


def path_of(h: int, seed: int, Y: int, key: str, ext: str, out: Path = OUT) -> Path:
    return Path(out) / f"h{h}" / f"T.h{h}.s{seed}.y{Y}.{key[:12]}.{ext}"


def have(h: int, seed: int, Y: int, key: str, out: Path = OUT) -> bool:
    return all(path_of(h, seed, Y, key, e, out).exists() for e in ("parquet", "json"))


def save(res: dict, h: int, seed: int, Y: int, key: str, dsha: str, code: str, out: Path = OUT) -> None:
    pq, js = path_of(h, seed, Y, key, "parquet", out), path_of(h, seed, Y, key, "json", out)
    if pq.exists() or js.exists():
        raise FileExistsError(f"шаг уже записан: {pq.name}")
    pq.parent.mkdir(parents=True, exist_ok=True)
    if "es" in res:  # ES-прогнозы шага (нужны K1p у h1); пишутся раньше основного файла
        res["es"].to_parquet(pq.with_name(pq.name.replace(".parquet", ".es.parquet")))
    res["test"].to_parquet(pq.with_suffix(".tmp"))
    os.replace(pq.with_suffix(".tmp"), pq)
    js.write_text(json.dumps({**res["meta"], "key": key, "code_sha": code, "data_sha": dsha, "opora_sha": opora_sha(h)}, indent=1, ensure_ascii=False, default=float))


def run(h: int, world: tuple, step_fn, dsha: str, code: str, budget_s: float, seeds=SEEDS, out: Path = OUT) -> tuple:
    """Обучает недостающие шаги горизонта h; step_fn(seed, Y) → результат шага. (готово, всего, секунд)."""
    t0, done, last = time.time(), 0, 0.0
    for seed in seeds:
        for Y in STEPS[h]:
            key = key_of(h, seed, Y, dsha, code)
            if have(h, seed, Y, key, out):
                done += 1
                continue
            if time.time() - t0 + last > budget_s:
                continue
            t1 = time.time()
            save(step_fn(seed, Y), h, seed, Y, key, dsha, code, out)
            last, done = time.time() - t1, done + 1
            print(f"h{h} seed={seed} Y={Y} готов за {last:.0f} с", flush=True)
    return done, len(seeds) * len(STEPS[h]), time.time() - t0


def load(h: int, dsha: str, code: str, out: Path = OUT) -> tuple:
    """({зерно: кадр date, ticker, rv, f}, мета); нет шага с текущим ключом — отказ; дата позже 31.12.2021 — отказ."""
    frames, metas = {}, []
    for seed in SEEDS:
        parts = []
        for Y in STEPS[h]:
            key = key_of(h, seed, Y, dsha, code)
            if not have(h, seed, Y, key, out):
                raise SystemExit(f"отказ: нет шага h{h} seed={seed} Y={Y} с текущим ключом")
            parts.append(pd.read_parquet(path_of(h, seed, Y, key, "parquet", out)))
            metas.append(json.loads(path_of(h, seed, Y, key, "json", out).read_text()))
        frames[seed] = pd.concat(parts, ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)
        if frames[seed]["date"].max() > CUT:
            raise SystemExit(f"отказ: ряд h{h} seed={seed} содержит дату позже {CUT.date()}")
    return frames, metas


def load_es(h: int, dsha: str, code: str, out: Path = OUT) -> dict:
    """{зерно: кадр ES-прогнозов всех шагов (date, ticker, rv, f_es, step)} — для K1p; нет файла — отказ."""
    res = {}
    for seed in SEEDS:
        parts = []
        for Y in STEPS[h]:
            pq = path_of(h, seed, Y, key_of(h, seed, Y, dsha, code), "parquet", out)
            parts.append(pd.read_parquet(pq.with_name(pq.name.replace(".parquet", ".es.parquet"))))
        res[seed] = pd.concat(parts, ignore_index=True)
    return res


def status(h: int, dsha: str, code: str, out: Path = OUT) -> tuple:
    ok = sum(have(h, s, Y, key_of(h, s, Y, dsha, code), out) for s in SEEDS for Y in STEPS[h])
    return ok, len(SEEDS) * len(STEPS[h])
