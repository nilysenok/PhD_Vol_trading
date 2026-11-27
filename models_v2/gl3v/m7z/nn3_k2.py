"""Контроль к2 для LSTM, GRU и упрощённых LSTM-32, GRU-32 (Ж-313 п. 5, лист Р3-NN; `NN3_CARD.md`, п. 2).

python3 -W ignore -m models_v2.gl3v.m7z.nn3_k2 register     # 24 пары реестра до счёта
python3 -W ignore -m models_v2.gl3v.m7z.nn3_k2 run          # по сохранённым рядам, dev и full; пишет M7-NN3-K2.csv
Ряд прогнозов циклически сдвинут внутри бумаги (`gjr3_k2`), цель не двигается; параметры сети не пересчитываются (↺ карточки, п. 2).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr

from . import gjr3_k2 as K2
from . import gjr_close_run as R
from ..m7 import spec

HERE = Path(__file__).resolve()
OUT = spec.OUT
CARD = R.DOC / "NN3_CARD.md"
SERIES = ("LSTM", "GRU", "LSTMS", "GRUS")
IDS = {m: {s: f"M7r3.{m}.k2.{s}" for s in ("dev", "full")} for m in SERIES}
NOTE = "Ж-313 Р3-NN: контроль к2 (циклический сдвиг ряда прогнозов) для LSTM, GRU, LSTM-32, GRU-32; исследовательский результат"
K2_CSV = OUT / "M7-NN3-K2.csv"
YEARS = {"dev": tuple(range(2017, 2022)), "full": tuple(range(2017, 2026))}


def path_of(m: str, scope: str, h: int) -> Path:
    base = f"M7-{m}" if m in ("LSTM", "GRU") else f"M7-NN3-{m[:-1]}"
    return OUT / f"{base}-{scope}_h{h}.parquet"


def calc_sha() -> str:
    return R.sha_of_v1(R.closure([HERE]))


def params_sha(m: str, scope: str) -> str:
    p = {"series": m, "scope": scope, "ndraw": K2.NDRAW, "minlag": K2.MINLAG, "seed": K2.SEED0, "years": YEARS[scope]}
    return hashlib.sha256((hashlib.sha256(CARD.read_bytes()).hexdigest() + json.dumps(p, sort_keys=True)).encode()).hexdigest()


def register() -> None:
    for m, d in IDS.items():
        for scope, sid in d.items():
            for h in spec.HORIZONS:
                reestr.register(sid, "M7", "r3", scope, calc_sha(), params_sha(m, scope), note=NOTE, h=h)


def guard(m: str, scope: str) -> None:
    rows = [r for r in reestr.read() if r["kind"] == "reg" and r["id"] == IDS[m][scope]]
    if {r["h"] for r in rows} != {str(h) for h in spec.HORIZONS}:
        raise SystemExit(f"{IDS[m][scope]}: не зарегистрирован на все h — счёт запрещён")
    if any(r["code_sha"] != calc_sha() or r["params_sha"] != params_sha(m, scope) for r in rows):
        raise SystemExit(f"{IDS[m][scope]}: code_sha или params_sha реестра != текущему")


def run() -> None:
    rows = []
    for m in SERIES:
        for scope in ("dev", "full"):
            guard(m, scope)
            for h in spec.HORIZONS:
                fr = pd.read_parquet(path_of(m, scope, h)).rename(columns={"y": "rv"})[["date", "ticker", "rv", "f"]]
                fr["date"] = pd.to_datetime(fr["date"])
                r = K2.run(fr, YEARS[scope], h)
                rows.append({"series": m, "scope": scope, "h": h, "draw": 0, "m17": r["m17_real"], "p": r["p"]})
                rows += [{"series": m, "scope": scope, "h": h, "draw": k + 1, "m17": v, "p": np.nan} for k, v in enumerate(r["m17_shift"])]
                reestr.record(IDS[m][scope], r["mean"], h=h)
                print("K2", m, scope, h, "real", round(r["m17_real"], 4), "shift mean", round(r["mean"], 4), "p", r["p"], flush=True)
    pd.DataFrame(rows).to_csv(K2_CSV, index=False, float_format="%.12g")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "run"])
    a = ap.parse_args(argv)
    {"register": register, "run": run}[a.cmd]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
