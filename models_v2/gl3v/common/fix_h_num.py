"""Числа версии без строки в KAL_OSN / KAL3_OSN (Р3-J-FX): М17 и D1 dev / full берутся из таблицы `FIX_READY` и сверяются с пересчётом из рядов."""
from __future__ import annotations

from . import fix_h_src as S

SRC_KAL, SRC_READY = "KAL_OSN/KAL3_OSN", "FIX_READY"
KEYS = ("m17_dev", "m17_full", "d1_dev", "d1_full")
TOL = 1.5e-4  # в FIX_READY числа округлены до 4 знаков (±5e-5); запас на округление «0,2781» против 0,278139
MISMATCH = "числа FIX_READY не сошлись с пересчётом из рядов"


def from_ready(v: dict, kr) -> dict | None:
    """Числа FIX_READY, если ряда нет в KAL, версия идёт с КЛ0 и в таблице есть все четыре числа; иначе None."""
    got = {"m17_dev": v.get("m17_dev"), "m17_full": v.get("m17_full_cal"), "d1_dev": v.get("d1_dev"), "d1_full": v.get("d1_full")}
    if kr is not None or v["kl"] != "KL0" or any(x is None for x in got.values()):
        return None
    return got | {k + "_raw": x for k, x in got.items()}


def source(v: dict, kr) -> str:
    """Откуда числа версии (пишется в манифест): KAL, FIX_READY с пересчётом, или только М17 full из FIX_READY."""
    if kr is not None and kr["selected"] == v["kl"]:
        return SRC_KAL
    return SRC_READY if from_ready(v, kr) else SRC_READY + " (только М17 full)"


def recompute(files: list, h: int) -> dict:
    """М17 и D1 dev / full из файлов ряда (зёрна усредняются в потерях, как `kal.evalu.pair_L`); окно dev — строгое, как в KAL."""
    import pandas as pd  # noqa: PLC0415

    from ..kal import evalu  # noqa: PLC0415

    fr = [pd.read_parquet(p)[["date", "ticker", "rv", "f"]] for p in files]
    L = evalu.pair_L(fr, fr)
    out = {}
    for w in ("dev", "full"):
        d = evalu.check(L, h, w)
        out |= {f"m17_{w}": d["M17"], f"d1_{w}": d["D1"]}
    return out


def mismatches(v: dict) -> list:
    """Расхождения чисел FIX_READY и пересчёта (пусто — сошлись); нет файлов ряда — одно сообщение."""
    files = S.raw_files(v["series_id"], v["h"])
    if not files:
        return [f"{MISMATCH}: нет файлов ряда"]
    got = recompute(files, v["h"])
    return [f"{MISMATCH}: {k} FIX_READY {v['numbers'][k]} против ряда {got[k]:.6f}"
            for k in KEYS if v["numbers"][k] is None or not abs(v["numbers"][k] - got[k]) <= TOL]
