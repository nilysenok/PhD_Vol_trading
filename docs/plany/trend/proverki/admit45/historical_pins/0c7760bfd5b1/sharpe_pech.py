#!/usr/bin/env python3
"""Л4: цепочка «позиции → напечатанный Шарп» S3/S4.

  --run           пересчёт stage5c на сохранённых и на перезапущенных (Л3) позициях, сверка, запись в docs/plany/trend/sharpe_pech/
  --reproduce-b   повтор отбора B по stage3c (≈4 мин), запись сводки в sharpe_pech/
  --check         сверка записанного с входами, пересчётом и SHARPE_PECH.md (ничего не пишет); печатает OK

Код moex_volatility не правится: stage5c/stage3c импортируются, их записи уходят во временный каталог.
"""
import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sharpe_pech_lib as L  # noqa: E402

DOC = L.ROOT / "docs" / "plany" / "trend" / "SHARPE_PECH.md"
KRS = ["macro", "vladelec", "flat016"]
INPUTS = {
    "walkforward/wf_positions_A.parquet": L.WF / "wf_positions_A.parquet",
    "walkforward/wf_positions_B.parquet": L.WF / "wf_positions_B.parquet",
    "walkforward/wf_positions_C.parquet": L.WF / "wf_positions_C.parquet",
    "walkforward/wf_positions_D.parquet": L.WF / "wf_positions_D.parquet",
    "msp/extended_perstrat.csv": L.EXT_CSV,
    "macro/key_rate_cbr.parquet": L.KR_MACRO,
    "fastbt/rates/key_rate_cbr_vladelec.csv": L.KR_VLAD,
}


def _old():
    return pd.read_csv(L.EXT_CSV)  # напечатанные результаты; рядов с датами нет


def best_kr(summ):
    """Ряд ставки с наименьшим max|Δ sharpe_excess| на сохранённых позициях."""
    s = summ[(summ["source"] == "saved") & (summ["column"] == "sharpe_excess")]
    return s.sort_values("max_abs").iloc[0]["kr"]


def run_all():
    L.OUT.mkdir(parents=True, exist_ok=True)
    old = _old()
    summs, cells = [], []
    cache = {}
    pos_saved = L.read_positions("saved")
    for kr in KRS:
        new = L.run_variants(pos_saved, L.kr_series(kr))
        cache[("saved", kr)] = new
        cmp_df = L.compare_old(new, old)
        cmp_df.to_csv(L.OUT / f"compare_saved_{kr}.csv", index=False)
        s = L.summary_by_kr(cmp_df)
        summs.append(s.assign(source="saved", kr=kr))
        cells.append(L.cells_table(new, old).assign(source="saved", kr=kr))
        wt = cmp_df.assign(bad=cmp_df["sharpe_trading_d"].abs() > L.TOL["sharpe_trading"])
        wt.groupby("weight_scheme")["bad"].agg(["sum", "count"]).to_csv(L.OUT / f"trading_mismatch_by_weight_{kr}.csv")
    summ = pd.concat(summs, ignore_index=True)
    kr = best_kr(summ)
    pos_c = L.read_positions("c22a")
    new_c = L.run_variants(pos_c, L.kr_series(kr))
    summs.append(L.summary_by_kr(L.compare_old(new_c, old)).assign(source="c22a", kr=kr))
    cells.append(L.cells_table(new_c, old).assign(source="c22a", kr=kr))
    pd.concat(summs, ignore_index=True).to_csv(L.OUT / "summary_by_kr.csv", index=False)
    pd.concat(cells, ignore_index=True).to_csv(L.OUT / "cells.csv", index=False)
    cache[("saved", kr)].to_csv(L.OUT / "variants_saved.csv", index=False)
    new_c.to_csv(L.OUT / "variants_c22a.csv", index=False)
    eq = []
    for a in L.APPS:
        for s in L.STRATS:
            r = L.pos_equal(pos_saved[a][pos_saved[a]["strategy"] == s], pos_c[a][pos_c[a]["strategy"] == s])
            eq.append(dict(approach=a, strategy=s, **r))
    pd.DataFrame(eq).to_csv(L.OUT / "positions_saved_vs_c22a.csv", index=False)
    ts = L.trade_stats(pos_saved["A"])
    ts.to_csv(L.OUT / "trades_cells_A.csv", index=False)
    L.trade_summary(ts).to_csv(L.OUT / "trades_summary_A.csv", index=False)
    json.dump({"best_kr": kr, "inputs": {k: L.sha256(p) for k, p in INPUTS.items()}},
              open(L.OUT / "meta.json", "w"), indent=1)
    print("best_kr", kr)


def reproduce_b():
    L.OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        new, log, res = L.replay_b_stage3c(td)
    saved = L.read_saved("B")
    j = new.merge(saved, on=["date", "ticker", "strategy", "year"], suffixes=("_n", "_s"), how="outer", indicator=True)
    both = j[j["_merge"] == "both"]
    d = (both["position_n"] - both["position_s"]).abs()
    a = L.read_saved("A").rename(columns={"position": "position_a"})
    sv = saved.merge(a[["date", "ticker", "strategy", "position_a"]], on=["date", "ticker", "strategy"])
    nz = sv[sv["position_a"] != 0]
    out = {"n_both": int(len(both)), "only_replay": int((j["_merge"] == "left_only").sum()),
           "only_saved": int((j["_merge"] == "right_only").sum()), "share_same": float((d == 0).mean()),
           "max_dpos": float(d.max()), "phases_chosen": {k: int(v) for k, v in pd.Series(log).value_counts().items()},
           "saved_B_same_support_as_A": bool(((sv["position_a"] != 0) == (sv["position"] != 0)).all()),
           "saved_B_over_A_min": float((nz["position"] / nz["position_a"]).min()),
           "saved_B_over_A_max": float((nz["position"] / nz["position_a"]).max())}
    json.dump(out, open(L.OUT / "B_replay_summary.json", "w"), indent=1, ensure_ascii=False)
    new.to_parquet(L.OUT / "B_replay_positions.parquet", index=False)
    res.to_csv(L.OUT / "B_replay_phases.csv", index=False)
    print(json.dumps(out, ensure_ascii=False))


def itog_rows(cells, trades):
    """Строки итоговой таблицы: показатель | напечатано | воспроизведено | расхождение."""
    rows = []
    for src, tag in (("saved", ""), ("c22a", " (позиции Л3)")):
        c = cells[(cells["source"] == src) & (cells["kr"] == cells.attrs.get("kr"))]
        for _, r in c.iterrows():
            rep = r["new_best_excess"]
            rows.append(f"| {r['strategy']} {r['approach']}: Шарп{tag} | {r['printed']:.2f} | {rep:.3f} | "
                        f"{rep - r['printed']:+.3f} |")
    for _, r in trades.iterrows():
        for k, name in (("tpy", "tpy_mean_cells"), ("wr", "wr_mean_cells")):
            pr = L.PRINTED_TRADES[(r["strategy"], k)]
            rows.append(f"| {r['strategy']} A: {'сделок/год' if k == 'tpy' else 'доля прибыльных, %'} | {pr} | "
                        f"{r[name]:.1f} | {r[name] - pr:+.1f} |")
    return rows


def check():
    errs = []
    meta = json.load(open(L.OUT / "meta.json"))
    for k, p in INPUTS.items():
        if L.sha256(p) != meta["inputs"].get(k):
            errs.append(f"sha входа изменился: {k}")
    text = DOC.read_text(encoding="utf-8")
    for k, h in meta["inputs"].items():
        if h not in text:
            errs.append(f"sha {k} не в SHARPE_PECH.md")
    cells = pd.read_csv(L.OUT / "cells.csv")
    cells.attrs["kr"] = meta["best_kr"]
    trades = pd.read_csv(L.OUT / "trades_summary_A.csv")
    for row in itog_rows(cells, trades):
        if row not in text:
            errs.append(f"строка таблицы не совпала с данными: {row}")
    with tempfile.TemporaryDirectory():
        new = L.run_variants(L.read_positions("saved"), L.kr_series(meta["best_kr"]))
    ref = pd.read_csv(L.OUT / "variants_saved.csv")
    j = new.merge(ref, on=L.KEYS, suffixes=("_n", "_r"))
    for c in ("sharpe_trading", "sharpe_excess", "sharpe_excess_9pct"):
        if len(j) != len(ref) or (j[c + "_n"] - j[c + "_r"]).abs().max() > 1e-9:
            errs.append(f"пересчёт не совпал с записанным: {c}")
    for a in L.APPS:
        d = L.read_saved(a)
        if d["date"].max() > L.CUTOFF:
            errs.append("данные позже 27.02.2026")
    return errs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", action="store_true")
    g.add_argument("--reproduce-b", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.run:
        run_all()
    elif a.reproduce_b:
        reproduce_b()
    else:
        errs = check()
        if errs:
            print("ОШИБКА:\n" + "\n".join(errs))
            return 1
        print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
