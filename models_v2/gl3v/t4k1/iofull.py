"""Р8-K1: запись и чтение рядов full принятых h (`T4K1H{h}.K1.full_h{h}.parquet`, `T4K1H{h}.X.<модель>.full_h{h}.parquet`) — просмотр, повторного выбора по full нет. Запись и отказ перезаписи — как в `io`."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t4k1 import calc as CA, io as IO, ladder as LD


def write_full(u: dict, out: Path = IO.OUT, log=print) -> int:
    h, key = u["h"], u["key"]
    files = {"K1": IO.frame_main(key, u["lnf"], key["lb0"].to_numpy(float), u["g2"]), f"X.{u['name']}": IO.frame_ref(key, u["ref"], u["g2"])}
    for i, d in files.items():
        log(f"h{h} {i} full: " + IO.write_series(IO.path_of(h, i, "full", out), d, IO.meta_now(h, i, "full")))
    return len(files)


def record_full(u: dict, path: Path = reestr.REESTR) -> None:
    h, key = u["h"], u["key"]
    years = tuple(range(2017, 2026))
    q = evalq.qlike(key["y"].to_numpy(float), np.exp(u["lnf"]))
    reestr.record(f"{LD.PREFIX[h]}K1.full", float(CA.d1_of_q(key, q, years)), path, h=h)
    reestr.record(f"{LD.PREFIX[h]}X.{u['name']}.full", float(u["ref"]["d1"]), path, h=h)


def load_full(h: int, name: str, out: Path = IO.OUT) -> dict:
    """Full-ряды h из файлов: key (date, ticker, tp, y, lb0), g2, lnf K1, зёрна модели (lnf0, lnf)."""
    d, meta = IO.read_series(h, "K1", "full", out)
    if meta.get("id") != f"T4K1H{h}.K1.full":
        raise ValueError(f"h{h}: чужая шапка full-файла")
    r, _ = IO.read_series(h, f"X.{name}", "full", out)
    j = sorted(int(c[4:]) for c in r.columns if c.startswith("lb_s"))
    return dict(h=h, name=name, key=d[IO.KEY + ["lb0"]], g2=d["g2"].to_numpy(float), lnf=d["lnf"].to_numpy(float),
                ref=dict(lnf0=[r[f"lb_s{x}"].to_numpy(float) for x in j], lnf=[r[f"lnf_s{x}"].to_numpy(float) for x in j]))
