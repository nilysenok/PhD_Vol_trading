"""Р3-T2H, упрощение h = 1: кандидат K-v (8 входов HARJ_D0, спецификация записанного dev-ряда `T2-K-v` h1) против точной `T2-FULL` h1, правило (10).

Регистрация до счёта: ряд `T2H.Kv` и калибровка `T2H.Kv.KL2` (КЛ2 задана листом, не выбирается). Расчёт — `upr.calc.compute` (та же процедура, что у T2U.*).
Правило (10) — дважды: на исходных рядах и на рядах с КЛ2 (КЛ2 у обеих сторон, dev — строгие ключи t⁺ ≤ 31.12.2021).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import data, m17_extra, reestr
from models_v2.gl3v.kal import pit
from models_v2.gl3v.t2h import cal
from models_v2.gl3v.upr import calc as ucalc, nums, series, spec as S

H, VARIANT = 1, "KL2"
OUT = S.R / "T2"
CELL = S.Cell("xgb_h1", "XGBoost, h = 1", "T2", H, "XGB", "T2H.Kv", "T2-FULL", "T2-X2a", "T2-K-v")
CAL_ID = "T2H.Kv.KL2"
CYCLE = "T2H"
HERE = Path(__file__).parent


def cal_code_sha() -> str:
    pit = (HERE.parent / "kal" / "pit.py").read_bytes()
    return hashlib.sha256(ucalc.code_sha("T2").encode() + pit + (HERE / "cal.py").read_bytes() + (HERE / "simp.py").read_bytes()).hexdigest()


def cal_params_sha() -> str:
    return hashlib.sha256(json.dumps({"base": CELL.uid, "variant": VARIANT, "h": H, "versus": CELL.precise_full}, sort_keys=True).encode()).hexdigest()


def register(path: Path = reestr.REESTR) -> int:
    """Две пары до расчёта: ряд и калибровка. Повтор — не ошибка. Возвращает число новых строк."""
    n = 0
    rows = [(CELL.uid, ucalc.code_sha("T2"), ucalc.params_sha(CELL), "упрощение (10), h = 1: K-v (8 входов) вместо T2-FULL; Р3-T2H"),
            (CAL_ID, cal_code_sha(), cal_params_sha(), "калибровка КЛ2 над T2H.Kv и T2-FULL (задана листом Р3-T2H, не выбирается)")]
    for id_, c, p, note in rows:
        try:
            reestr.register(id_, "T2", CYCLE, "full", c, p, note, path, h=H)
            n += 1
        except reestr.RegistryError as e:
            if "уже зарегистрирована" not in str(e):
                raise
    return n


def cal_path(seed: int, out: Path = OUT) -> Path:
    return out / f"{CAL_ID}_h{H}_s{seed}.parquet"


def save_cal(out: Path = OUT) -> None:
    """Ряд T2H.Kv с КЛ2 по зёрнам (date, ticker, y, F, c). Готовый файл с тем же содержимым не трогается; с иным — отказ."""
    for seed, d in zip(S.SEEDS, series.load(CELL.uid, H, out)):
        m = cal.with_tp(d, H)
        k = pit.factor(m, VARIANT)
        new = pd.DataFrame({"date": m["date"], "ticker": m["ticker"], "y": m["rv"], "F": m["f"].to_numpy(float) * k, "c": k})
        p = cal_path(seed, out)
        if p.exists():
            if not pd.read_parquet(p).equals(new):
                raise SystemExit(f"{p.name}: ряд уже записан с иным содержимым — перезапись запрещена")
            continue
        new.to_parquet(p.with_suffix(".tmp"))
        os.replace(p.with_suffix(".tmp"), p)


def compute(out: Path = OUT, reg: Path = reestr.REESTR) -> None:
    """Ряд K-v h1 на full (3 зерна); регистрация обязательна (проверяет `upr.calc`). Затем результат калибровки в реестр."""
    ucalc.compute(CELL, out=out, reg=reg)
    if any(r["kind"] == "res" and r["id"] == CAL_ID and r["h"] == str(H) for r in reestr.read(reg)):
        return
    if not any(r["kind"] == "reg" and r["id"] == CAL_ID and r["h"] == str(H) for r in reestr.read(reg)):
        raise SystemExit(f"{CAL_ID}: нет регистрации — расчёт запрещён")
    save_cal(out)  # ряд КЛ2 на диск ДО строки res (порядок: ряд → результат)
    L = nums.pair_L(cal.calibrate(series.load(CELL.uid, H, out), H, VARIANT), cal.calibrate(series.load(CELL.precise_full, H), H, VARIANT))
    reestr.record(CAL_ID, float(L[L["year"].isin(S.FULL_YEARS)]["a"].mean()), path=reg, h=H)  # D2 full 2017–2025, справочно


def stats_raw(out: Path = OUT) -> dict:
    return nums.cell_stats(CELL, out)


def stats_cal(out: Path = OUT) -> dict:
    """Правило (10) на рядах с КЛ2: full 2017–2025; dev — строгое окно (подвыборка калиброванного ряда по ключам dev)."""
    Fp = cal.calibrate(series.load(CELL.precise_full, H), H, VARIANT)
    Fs = cal.calibrate(series.load(CELL.uid, H, out), H, VARIANT)
    L = nums.pair_L(Fp, Fs)
    Ld = m17_extra.strict(L, H)
    full, dev = nums._win(L, S.FULL_YEARS), nums._win(Ld, S.DEV_YEARS)
    LD = Ld[Ld["year"].isin(S.DEV_YEARS)]
    dm = nums.dm_precise_better(LD, H)
    g = S.goal(CELL)
    return {"goal": g, "full": full, "dev": dev, "n_dev": len(LD), "p1_dev": dm["p1"], "t_dev": dm["t"],
            "p1_full": nums.dm_precise_better(L[L["year"].isin(S.FULL_YEARS)], H)["p1"],
            "decision": nums.decide(full["a"]["m17"], full["b"]["m17"], dm["p1"], g)}


def seeds_ok() -> bool:
    return all(p.exists() for p in S.paths(CELL.uid, H))


if __name__ == "__main__":
    import sys
    assert data.HARJ_D0 and len(data.HARJ_D0) == 8
    if sys.argv[1:] == ["register"]:
        print("новых строк:", register())
    elif sys.argv[1:] == ["compute"]:
        compute()
    else:
        raise SystemExit("register | compute")
