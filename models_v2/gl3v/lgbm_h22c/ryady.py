"""Ряды листа: слои H22-8 / H22-9 над S3, контроли, S4, ансамбли F3 × MON и F3 × EQ22 под слоями. Обучений нет; параметры PIT пересчитываются на каждом ряде заново."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.lgbm_h22a.load import SEEDS
from models_v2.gl3v.lgbm_h22c import market
from models_v2.gl3v.lgbm_h22c.env import Env, gmix

VARIANTS = tuple((k, m, lv) for k in (1.5, 2.0) for m in (66, 126) for lv in ("L504", "s22") if (k, m, lv) != (market.K, market.MEM, "L504"))
ENS = {"MON": ("mon", 0.5), "MON25": ("mon", 0.25), "EQ": ("eq", 0.5)}  # id → (второй член, вес на нём); вес записан до счёта


def base_series(e: Env) -> tuple:
    """F3, зёрна NOES, S3 (ряд листа H22A, считается тем же кодом) и S3 зёрен."""
    D, S = e.D, {}
    S["F3"] = D["f3"].to_numpy()
    for s in SEEDS:
        S[f"N{s}"] = D[f"n{s}"].to_numpy()
    S["S3"] = e.s3(S["F3"])
    for s in SEEDS:
        S[f"S3.{s}"] = e.s3(S[f"N{s}"])
    return S, {}


def stage_series(e: Env, S: dict, par: dict) -> None:
    """Потолок H22-8 (+ контроли и семь соседних вариантов), календарь H22-9 (γ = 0,5; контроль «переставленные категории»; γ PIT — справочно)."""
    S["CAP"], par["CAP.beta"] = e.cap(S["S3"])
    for s in SEEDS:
        S[f"CAP.{s}"] = e.cap(S[f"S3.{s}"])[0]
    S["CAP.c252"], S["CAP.call"] = e.cap(S["S3"], shift=market.SHIFT_CTRL)[0], e.cap(S["S3"], always=True)[0]
    for k, m, lv in VARIANTS:
        S[f"CAP.v.{k}.{m}.{lv}"] = e.cap(S["S3"], k=k, mem=m, lev=lv)[0]
    S["CAL"] = e.cal(S["S3"], 0.5)[0]
    for s in SEEDS:
        S[f"CAL.{s}"] = e.cal(S[f"S3.{s}"], 0.5)[0]
    S["CAL.perm"] = e.cal(S["S3"], 0.5, perm=True)[0]
    S["CAL.pit"], par["CAL.gamma"] = e.cal(S["S3"])


def s4_series(e: Env, S: dict, par: dict, use_cal: bool) -> None:
    """S4 как в H22-10: потолок, затем календарь (γ PIT). use_cal = False — календарь не прошёл условие слагаемого, S4 = «S3 → потолок».
    Всегда считается и буквальный S4L (потолок → календарь γ PIT) и S4 с γ = 0,5 — таблица устойчивости."""
    cap_s = e.cap(S["S3"])[0]
    S["S4L"], par["S4L.gamma"] = e.cal(cap_s)
    S["S4g5"] = e.cal(cap_s, 0.5)[0]
    S["S4"] = S["S4L"] if use_cal else S["CAP"]
    for s in SEEDS:
        S[f"S4L.{s}"] = e.layers4(S[f"S3.{s}"])
        S[f"S4.{s}"] = S[f"S4L.{s}"] if use_cal else S[f"CAP.{s}"]
    S["S4.c252"] = e.layers4(S["S3"], shift=market.SHIFT_CTRL)
    S["S4.call"] = e.layers4(S["S3"], always=True)
    S["S4.perm"] = e.cal(S["CAP"], perm=True)[0]
    S["S4.rev"] = e.cap(e.cal(S["S3"])[0])[0]  # обратный порядок — справочно


def second(e: Env, kind: str):
    """Второй член ансамбля: (ряд, ряды зёрен): MON — T3c11.M22, EQ — T3c11.EQ22."""
    D = e.D
    if kind == "mon":
        return D["mon"].to_numpy(), {s: D[f"m{s}"].to_numpy() for s in SEEDS}
    return np.exp(np.mean([np.log(e.eq[s]) for s in SEEDS], axis=0)), dict(e.eq)


def ens_series(e: Env, S: dict, use_cal: bool) -> None:
    """Ансамбль (геом. среднее F3 и второго члена с весом w, по зёрнам) → срез → пол → потолок [→ календарь]; контроль уровня — F3 со сдвигом уровня ансамбля под теми же слоями."""
    for name, (kind, w) in ENS.items():
        b, bs = second(e, kind)
        pre = gmix(S["F3"], b, w)
        S[f"{name}.pre"], S[f"{name}.S3"] = pre, e.s3(pre)
        S[f"{name}.ALL"] = e.layers4(S[f"{name}.S3"], use_cal)
        for s in SEEDS:
            S[f"{name}.S3.{s}"] = e.s3(gmix(S[f"N{s}"], bs[s], w))
            S[f"{name}.ALL.{s}"] = e.layers4(S[f"{name}.S3.{s}"], use_cal)
        ctrl = e.level_ctrl(pre)
        S[f"{name}.c.pre"], S[f"{name}.c.S3"] = ctrl, e.s3(ctrl)
        S[f"{name}.c.ALL"] = e.layers4(S[f"{name}.c.S3"], use_cal)
