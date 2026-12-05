"""Ряды листа В16-RVI22 (карточки H22-50…52): F3 / MON с блоком внешних признаков (RVI и др.), контроли блока, ряды «мира с исключением» пар IRAO.

Обучение шага — `lgbm_h22h.members.fit_step` (импорт без правки; схема F3, P-деление, n = n_json, `n_jobs = 1`): к 234 признакам справа дописывается блок (NaN остаётся NaN), монотонность у столбцов блока 0.
Обучающие строки — как у базы (без исключения пар IRAO), кроме рядов `*_x`. Контроль `shift` — блок, сдвинутый циклически на 252 сессии; `perm` — блок с перестановкой лет.
Ключ ряда (Д5) = хэш кода, входов (панель, внешние файлы, список пар), конфигурации и самого блока. Хранилище и атомарная запись — функции `lgbm_h22h.store` (параметр `out`).
После регистрации карточек файл не правится (ключ рядов включает его sha).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h22h import har, members as HM, store as HS
from models_v2.gl3v.lgbm_h22n import panel
from models_v2.gl3v.lgbm_h22v import vneshnie as V

REPO = HS.REPO
OUT = REPO / "data/regen/gl3v_lgbm/h22v"
HERE = Path(__file__).resolve().parent
SEEDS, YEARS, TOTAL = HM.SEEDS, HM.YEARS, 15
# ряд → (ряд-основа lgbm_h22h, столбцы блока, контроль блока, исключать пары IRAO)
SPEC = {
    "K_F3": ("F3k0", (), None, False), "K_MON": ("MONk0", (), None, False),  # известный ответ (код листа без блока)
    "Fr": ("F3k0", V.BLOCK_RVI, None, False), "Mr": ("MONk0", V.BLOCK_RVI, None, False), "Fv": ("F3k0", V.BLOCK_FULL, None, False),
    "Fr_s": ("F3k0", V.BLOCK_RVI, "shift", False), "Fr_p": ("F3k0", V.BLOCK_RVI, "perm", False),
    "Mr_s": ("MONk0", V.BLOCK_RVI, "shift", False), "Mr_p": ("MONk0", V.BLOCK_RVI, "perm", False),
    "Fv_s": ("F3k0", V.BLOCK_FULL, "shift", False), "Fv_p": ("F3k0", V.BLOCK_FULL, "perm", False),
    "Fr_x": ("F3x", V.BLOCK_RVI, None, True), "Mr_x": ("MONx", V.BLOCK_RVI, None, True), "Fv_x": ("F3x", V.BLOCK_FULL, None, True),
}
MAIN = ("Fr", "Mr", "Fv")
CONTROLS = {"Fr": ("Fr_s", "Fr_p"), "Mr": ("Mr_s", "Mr_p"), "Fv": ("Fv_s", "Fv_p")}
XWORLD = {"Fr": "Fr_x", "Mr": "Mr_x", "Fv": "Fv_x"}
CARD = {"Fr": "H22-50", "Mr": "H22-51", "Fv": "H22-52"}


def inputs(root) -> dict:
    """Панель, признаки и таблица внешних признаков по сессиям (все ≤ 31.12.2021)."""
    pr, X0, y, cols0 = panel.build_matrix(root)
    F, info = V.features(V.market(root))
    if not pr["date"].isin(F.index).all():
        raise SystemExit("отказ: даты панели вне календаря внешних признаков")
    return {"pr": pr, "X0": X0, "y": y, "cols0": cols0, "F": F, "info": info, "excl": har.excluded(pr, har.read_pary())}


def matrix(inp: dict, name: str) -> tuple:
    """(X, cols, sha блока): матрица шага ряда `name` и хэш использованного блока."""
    _, block, ctl, _ = SPEC[name]
    G = inp["F"][list(block)]
    G = {None: lambda g: g, "shift": V.shift_cyclic, "perm": V.permute_years}[ctl](G) if block else G
    B = G.reindex(inp["pr"]["date"]).to_numpy(float) if block else np.empty((len(inp["pr"]), 0))
    X = np.column_stack([inp["X0"], B]) if block else inp["X0"]
    return X, list(inp["cols0"]) + list(block), hashlib.sha256(np.ascontiguousarray(B).tobytes()).hexdigest()


def code_sha() -> str:
    """sha256 кода: код листа H22H (обучение шага, HAR, панель, закрытые модули), внешние признаки и этот файл."""
    h = hashlib.sha256(HS.code_sha().encode())
    for p in (HERE / "vneshnie.py", Path(__file__)):
        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode())
    return h.hexdigest()


def data_sha(root) -> str:
    """Хэш входов (Д5): панель, внешние файлы, список пар."""
    return hashlib.sha256(f"{HS.data_sha(root)}|{V.ext_sha()}".encode()).hexdigest()


def key_of(name: str, seed: int, Y: int, dsha: str, bsha: str, cols: list, code: str | None = None) -> str:
    cfg = json.dumps({"series": name, "spec": SPEC[name], "seed": seed, "year": Y, "params": HM.params(SPEC[name][0], seed, Y, cols), "bsha": bsha}, sort_keys=True, default=str)
    return hashlib.sha256(f"{cfg}|{code or code_sha()}|{dsha}".encode()).hexdigest()


def fit_one(inp: dict, name: str, X, cols, Y: int, seed: int) -> dict:
    res = HM.fit_step(SPEC[name][0], inp["pr"], X, inp["y"], cols, Y, seed, inp["excl"])
    res["meta"].update({"member": name, "n_cols": len(cols), "block_nan": int(np.isnan(X[:, len(inp["cols0"]):]).sum())})
    return res


def run(name: str, root, budget_s: float, out: Path = OUT, inp: dict | None = None) -> tuple:
    """Обучает недостающие шаги ряда в пределах бюджета; (готово, всего, секунд)."""
    t0, inp = time.time(), inp or inputs(root)
    X, cols, bsha = matrix(inp, name)
    dsha, code, done, last = data_sha(root), code_sha(), 0, 0.0
    for seed in SEEDS:
        for Y in YEARS:
            key = key_of(name, seed, Y, dsha, bsha, cols, code)
            if HS.have(name, seed, Y, key, out):
                done += 1
            elif time.time() - t0 + last <= budget_s:
                t1 = time.time()
                HS.save(fit_one(inp, name, X, cols, Y, seed), key, dsha, code, out)
                last, done = time.time() - t1, done + 1
                print(f"{name} seed={seed} year={Y} готов за {last:.0f} с", flush=True)
    return done, TOTAL, time.time() - t0


def load(name: str, root, inp: dict | None = None, out: Path = OUT) -> tuple:
    """(кадры по зёрнам, мета шагов); нет шага с текущим ключом — отказ."""
    inp = inp or inputs(root)
    X, cols, bsha = matrix(inp, name)
    dsha, code, frames, metas = data_sha(root), code_sha(), {}, []
    for seed in SEEDS:
        parts = []
        for Y in YEARS:
            key = key_of(name, seed, Y, dsha, bsha, cols, code)
            if not HS.have(name, seed, Y, key, out):
                raise SystemExit(f"отказ: нет шага {name} seed={seed} год {Y} с текущим ключом — обучить командой --fit {name}")
            parts.append(pd.read_parquet(HS.path_of(name, seed, Y, key, "parquet", out)))
            metas.append(json.loads(HS.path_of(name, seed, Y, key, "json", out).read_text()))
        frames[seed] = pd.concat(parts, ignore_index=True)
        if frames[seed]["date"].max() > panel.CUT:
            raise SystemExit(f"отказ: ряд {name} seed={seed} содержит дату позже {panel.CUT.date()}")
    return frames, metas


def status(root, out: Path = OUT, inp: dict | None = None) -> list:
    """Строки состояния рядов: готово шагов, секунды, деревья."""
    inp, rows, dsha, code = inp or inputs(root), [], data_sha(root), code_sha()
    for nm in SPEC:
        X, cols, bsha = matrix(inp, nm)
        ok = [json.loads(HS.path_of(nm, s, Y, k, "json", out).read_text()) for s in SEEDS for Y in YEARS if HS.have(nm, s, Y, (k := key_of(nm, s, Y, dsha, bsha, cols, code)), out)]
        rows.append({"series": nm, "done": f"{len(ok)}/{TOTAL}", "wall_s": round(sum(m["wall_s"] for m in ok), 1), "n_trees_mean": round(sum(m["n_trees"] for m in ok) / max(1, len(ok)), 1)})
    return rows
