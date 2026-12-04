#!/usr/bin/env python3
"""Л3: перезапуск S3/S4 daily (A/B/C/D) и сверка с сохранённым.

  --run TAG [--commit SHA] [--tickers A,B] [--workers N<=2]  счёт в docs/plany/trend/perezapusk/TAG/
  --compare TAG                                               сводки расхождений в тот же каталог
  --check                                                     сверка сводок с PEREZAPUSK.md (ничего не пишет)

Код moex_volatility не правится; walkforward_v4/ не пишется (sha до/после — snap_before.json / snap_after.json).
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd  # noqa: E402
import perezapusk_lib as L  # noqa: E402

OUT = L.ROOT / "docs" / "plany" / "trend" / "perezapusk"
DOC = L.ROOT / "docs" / "plany" / "trend" / "PEREZAPUSK.md"
TICKERS = ["AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR",
           "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR"]
_G = {}


def _scripts_for(commit):
    if not commit:
        return None
    d = Path(tempfile.mkdtemp(prefix="perezapusk_src_"))
    p = subprocess.run(f"git archive {commit} moex_volatility/scripts | tar -x -C {d}",
                       shell=True, cwd=L.ROOT, capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"git archive {commit}: {p.stderr}")
    return d / "moex_volatility" / "scripts"


def _init(scripts):
    _G["swf"], _G["v4"] = L.load_modules(scripts)
    _G["daily"], _G["vpred"] = L.load_inputs(_G["swf"])


def _work(args):
    ticker, tag = args
    t = time.time()
    rows, trades = L.run_ticker(_G["swf"], _G["v4"], _G["daily"], _G["vpred"], ticker)
    d = OUT / tag
    L.to_frame(rows).to_parquet(d / f"pos_{ticker}.parquet", index=False)
    pd.DataFrame(trades).to_parquet(d / f"trades_A_{ticker}.parquet", index=False)
    return ticker, round(time.time() - t, 1), len(rows)


EXEC_FILES = ("strategies_walkforward_v4.py", "strategies_walkforward.py")


def exec_shas(scripts=None):
    """sha256 исполняемых файлов запуска: из каталога `scripts` (git archive коммита) или из рабочего дерева."""
    import hashlib
    base = Path(scripts) if scripts else L.ROOT / "moex_volatility" / "scripts"
    return {n: hashlib.sha256((base / n).read_bytes()).hexdigest() for n in EXEC_FILES}


def _snap(path):
    d = L.dir_shas(L.SAVED)
    Path(path).write_text(json.dumps(d, indent=1, sort_keys=True))
    return d


def cmd_run(a):
    import multiprocessing as mp
    if a.workers > 2:
        raise SystemExit("не более 2 процессов счёта")
    d = OUT / a.tag
    d.mkdir(parents=True, exist_ok=True)
    scripts = _scripts_for(a.commit)
    before = _snap(d / "snap_before.json")
    tickers = a.tickers.split(",") if a.tickers else TICKERS
    todo = [(t, a.tag) for t in tickers if not (d / f"pos_{t}.parquet").exists()]
    t0 = time.time()
    log = d / "timing.jsonl"
    ctx = mp.get_context("fork")
    with ctx.Pool(a.workers, initializer=_init, initargs=(scripts,)) as pool:
        for tk, sec, n in pool.imap_unordered(_work, todo):
            with open(log, "a") as f:
                f.write(json.dumps({"ticker": tk, "sec": sec, "rows": n}) + "\n")
            print(f"{tk} {sec}s rows={n}", flush=True)
    meta = {"tag": a.tag, "commit": a.commit or "worktree", "workers": a.workers,
            "wall_sec": round(time.time() - t0, 1), "cutoff": str(L.CUTOFF.date()),
            "scripts_sha256": exec_shas(scripts)}
    (d / f"meta_run_{int(t0)}.json").write_text(json.dumps(meta, indent=1))
    after = _snap(d / "snap_after.json")
    if before != after:
        raise SystemExit("ОШИБКА: файлы walkforward_v4/ изменились")
    print("walkforward_v4 sha до == после:", before == after)


def load_new(tag):
    fs = sorted((OUT / tag).glob("pos_*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True), len(fs)


def cmd_compare(a):
    new, k = load_new(a.tag)
    new = L.clip_date(new, "date")
    old = L.load_saved()
    old = old[old["ticker"].isin(new["ticker"].unique())]
    meta, summ, by = L.compare(new, old)
    d = OUT / a.tag
    summ.to_csv(d / "summary.csv", index=False)
    by.to_csv(d / "by_ticker_year.csv", index=False)
    meta.update({"tickers": k, "rows_new": len(new), "rows_old": len(old),
                 "max_date_new": str(new["date"].max().date())})
    (d / "summary_meta.json").write_text(json.dumps(meta, indent=1))
    print(summ.to_string())


def render(summ):
    out = ["| strategy | approach | n | share_same | max_dpos | max_dret | only_new | only_old |",
           "|---|---|---|---|---|---|---|---|"]
    for r in summ.itertuples():
        out.append(f"| {r.strategy} | {r.approach} | {r.n} | {r.share_same:.6f} | {r.max_dpos:.6g} "
                   f"| {r.max_dret:.6g} | {r.only_new} | {r.only_old} |")
    return out


def cmd_check():
    doc = DOC.read_text() if DOC.exists() else ""
    bad = []
    tags = [p.parent.name for p in sorted(OUT.glob("*/summary.csv"))]
    if not tags:
        bad.append("нет ни одной summary.csv")
    for tag in tags:
        for line in render(pd.read_csv(OUT / tag / "summary.csv")):
            if line not in doc:
                bad.append(f"{tag}: строка не найдена в PEREZAPUSK.md: {line}")
        b, af = OUT / tag / "snap_before.json", OUT / tag / "snap_after.json"
        if not (b.exists() and af.exists() and b.read_text() == af.read_text()):
            bad.append(f"{tag}: snap_before != snap_after")
    cur = L.dir_shas(L.SAVED)
    for tag in tags:
        if json.loads((OUT / tag / "snap_before.json").read_text()) != cur:
            bad.append(f"{tag}: walkforward_v4/ сейчас отличается от снимка")
    print("OK" if not bad else "FAIL\n" + "\n".join(bad))
    return 0 if not bad else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--compare")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--commit")
    ap.add_argument("--tickers")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.check:
        return cmd_check()
    if a.run:
        a.tag = a.run
        return cmd_run(a)
    if a.compare:
        a.tag = a.compare
        return cmd_compare(a)
    ap.error("нужен --run, --compare или --check")


if __name__ == "__main__":
    sys.exit(main() or 0)
