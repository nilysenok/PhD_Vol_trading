"""Р3-NN, п. 6: доказательство, что ряды получены обучением, а не чужим кэшем; воспроизведение основного кэша. Пишет `NN3_CACHE.csv`.

python3 -W ignore -m models_v2.gl3v.m7z.nn3_repro        # один раз, после обучения; существующий файл не перезаписывает
Строки: (1) кэш основных рядов — число файлов, время файлов против времени регистрации `M7b.*`; (2) кэш упрощённых рядов — то же против первого запуска
`R3NN-train-*` в журнале и совпадение `calc_sha` / `params_sha` в каждом файле; (3) шесть шагов основного кэша переобучены текущим кодом (`nn3_fit` при `hidden = 64`,
то есть сеть основного ряда) и сравнены с файлом кэша: совпадение трёх зёрен побитно.
"""
from __future__ import annotations

import csv
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data as D
from models_v2.gl3v.common import reestr
from models_v2.gl3v.common import zapusk

from . import nn3_fit as NF
from . import nn3_train as TR
from ..m7 import spec

CSV = TR.R.DOC / "NN3_CACHE.csv"
STEPS = (("lstm", "SBER", 1, 2019), ("gru", "SBER", 1, 2019), ("lstm", "MTLR", 5, 2021), ("gru", "MTLR", 5, 2021), ("lstm", "VTBR", 22, 2018), ("gru", "VTBR", 22, 2018))


def _t(ts: float) -> str:
    return datetime.fromtimestamp(ts).isoformat(timespec="seconds")


def facts() -> list:
    rows = []
    main = sorted((spec.OUT / "cache").glob("*.parquet"))
    reg = min(r["time"] for r in reestr.read() if r["kind"] == "reg" and r["id"].startswith("M7b.") and r["id"].split(".")[1] in ("LSTM", "GRU"))
    mt = [p.stat().st_mtime for p in main]
    rows.append({"kind": "cache_main", "n_files": len(main), "first": _t(min(mt)), "last": _t(max(mt)), "ref": reg, "ok": _t(min(mt)) >= reg, "note": "ключ кэша — только имя файла; время файлов ≥ регистрации M7b"})
    new = sorted(TR.CACHE.glob("*.parquet"))
    start = min(r["started_at"] for r in zapusk.read() if r["task_id"].startswith("R3NN-train-"))[:19]
    mt = [p.stat().st_mtime for p in new]
    sha_ok = all((c := pd.read_parquet(p, columns=["calc_sha", "params_sha"])).iloc[:, 0].eq(TR.calc_sha()).all() and c.iloc[:, 1].nunique() == 1 for p in new)
    rows.append({"kind": "cache_nn3", "n_files": len(new), "first": _t(min(mt)), "last": _t(max(mt)), "ref": start, "ok": bool(_t(min(mt)) >= start and sha_ok),
                 "note": "каталог создан запуском R3NN-train-*; calc_sha и params_sha в каждом файле = текущим"})
    return rows


def repro() -> list:
    panels, rows = {}, []
    for arch, tk, h, Y in STEPS:
        sc = "dev" if Y <= 2021 else "full"
        P = panels.setdefault(sc, D.load(sc))
        g = P[P["ticker"] == tk].sort_values("date").reset_index(drop=True)
        r, c = NF.run_step(g, h, Y, arch, 64), pd.read_parquet(spec.OUT / "cache" / f"{arch}_{tk}_h{h}_{Y}.parquet")
        same = all(np.array_equal(r[f"yh{s}"].to_numpy(), c[f"yh{s}"].to_numpy()) for s in spec.SEEDS)
        rows.append({"kind": "repro", "n_files": 1, "first": f"{arch} {tk} h={h} Y={Y}", "last": "", "ref": "hidden=64, три зерна", "ok": bool(same), "note": "побитное совпадение прогнозов"})
    return rows


def main() -> int:
    if CSV.exists():
        raise SystemExit(f"{CSV.name} уже есть: не перезаписывается")
    rows = facts() + repro()
    with open(CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["kind", "n_files", "first", "last", "ref", "ok", "note"])
        w.writeheader()
        w.writerows(rows)
    print(pd.DataFrame(rows)[["kind", "n_files", "first", "ok"]].to_string())
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
