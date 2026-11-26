"""Таблицы отчёта T2 по готовым рядам и decisions_h<h>.json: D1/D2 dev, по годам, к X0b и к предыдущей ступени, DM, A1–A7.

CLI: python3 -m models_v2.gl3v.t2.report --h {1,5,22} → docs/otchety/gl3v/T2/C1/TABLES_C1_h<h>.md (только чтение рядов).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.t2 import chain, core, rule, store

DOC = core.ROOT / "docs/otchety/gl3v/T2/C1"
ORDER = ["X0b", "X1a", "X1d", "X2a", "X2b", "X3c", "X3a", "X3b", "X4a", "X4b", "X4b-R", "X6a", "X6b", "X5-S1", "X5-S2", "X5-S3", "X5-S4",
         "X2a-A", "X2b-A", "X3c-A", "X4a-A", "X6a-A", "X6b-A", "K-v", "K-a"]


def _seeds(id_: str, h: int) -> tuple:
    return tuple(s for s in (42, 43, 44) if store.path(id_, h, s).exists())


OLD = {"X0b", "X1a", "X1d", "X2a", "X2b", "X3c", "X3a", "X3b"}  # ступени до X4: ids без суффикса ревизии


def row(h: int, id_: str, keys, x0, dec_rows: dict, sfx: str = "") -> dict:
    ser = {s: store.load(id_, h, s, keys) for s in _seeds(id_, h)}
    Ls = [evalq.align({"m": d[["date", "ticker", "rv", "f"]]}) for d in ser.values()]
    d1s = [float(evalq.d1(L, ["m"], rule.YEARS)["m"]) for L in Ls]
    yr = pd.concat([evalq.by_year(L, ["m"])["m"] for L in Ls], axis=1).mean(axis=1)
    d2 = float(np.mean([evalq.d2(L, ["m"], rule.YEARS)["m"] for L in Ls]))
    out = {"id": id_, "seeds": len(ser), "D1": np.mean(d1s), "sd": np.std(d1s, ddof=1) if len(d1s) > 1 else np.nan, "D2": d2,
           **{str(y): float(yr.loc[y]) for y in rule.YEARS}, "trees": [int(v) for v in ser[min(ser)].groupby("step")["trees"].first()]}
    if len(ser) == 3 and len(x0) == 3:
        out["vs_X0b_%"] = rule.compare(x0, ser, h, 0.0)["gain_pct"]
    out.update(dec_rows.get(id_.removeprefix("T2-").removesuffix(sfx) if sfx else id_.removeprefix("T2-"), {}))
    return out


def dec_index(dec: dict) -> dict:
    """{id: {vs_prev_%, p_NW1, A (строка 1/0), принята}} по ступеням решений."""
    idx = {}
    for stage, d in dec.items():
        if stage == "FREEZE" or "vs_prev" not in d:
            continue
        for n, r in d["vs_prev"].items():
            key = n if n.startswith("X") and "-" not in n else (f"X5-{n}" if n.startswith("S") else n)
            idx[key] = {"vs_prev_%": r["gain_pct"], "p_NW1": r["p_nw1"], "A1-A7": "".join(str(int(v)) for v in r["A"].values()),
                        "A6_alt": int(r.get("A6_alt", r["A"]["A6"])), "out_%": r["out_new"], "out_alt_%": r.get("out_new_alt", np.nan),
                        "принята": "да" if d.get("winner") in (n, "принята (обязательная)") else "нет"}
    return idx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--rev", default="", help="ревизия цепочки (chain --rev): TABLES_C1_h<h>.<rev>.md, ids от X4 с суффиксом")
    a = ap.parse_args()
    h = a.h
    ch = chain.Chain(h, a.rev)
    sfx = ch.sfx
    pe = store.OUT / f"decisions_extra_h{h}{sfx}.json"
    if pe.exists():
        ch.dec.update(json.loads(pe.read_text()))
    ch.ctx(chain.X1A)
    keys = ch.keys
    x0 = {s: store.load("T2-X0b", h, s, keys) for s in _seeds("T2-X0b", h)}
    di = dec_index(ch.dec)
    ids = [(n, f"T2-{n}" if n in OLD else f"T2-{n}{sfx}") for n in ORDER]
    rows = [row(h, i, keys, x0, di, sfx if n not in OLD else "") for n, i in ids if store.path(i, h, 42).exists()]
    df = pd.DataFrame(rows)
    f = DOC / f"TABLES_C1_h{h}{sfx}.md"
    head = f"# TABLES_C1_h{h} — T2, цикл 1, dev 2017–2021 (шкала О, QLIKE; среднее 3 зёрен; до аудита; dev-числа — потолок)\n\n"
    f.write_text(head + df.to_markdown(index=False, floatfmt=".4f") + "\n\nFREEZE: " + json.dumps(ch.dec.get("FREEZE", {}), ensure_ascii=False) + "\n")
    print(f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
