#!/usr/bin/env python3
"""Проверки data/fwd2 (E1, Ж-302): манифест ↔ файлы ↔ перекрытие с data/fwd/*. ТОЛЬКО ЧТЕНИЕ: ничего не пишет и не создаёт.
  python3 scripts/dannye/fwd2_m10_check.py [--check] [--out DIR]       rc 0 — FAIL нет"""
import argparse
import datetime as dt
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fwd2_m10_io as X  # noqa: E402

DTYPES = {"begin": "datetime64[ms]", "open": "float64", "high": "float64", "low": "float64", "close": "float64", "volume": "int64", "value": "float64"}


def _row_checks(r, df, add):
    day, kind, k = dt.date.fromisoformat(r["day"]), r["kind"], f"{r['secid']} {r['day']} {r['kind']}"
    add(k, "схема столбцов и типов", {c: str(t) for c, t in df.dtypes.items()} == DTYPES)
    add(k, "число баров, первый и последний begin = манифест", (len(df), str(df["begin"].min()), str(df["begin"].max())) == (r["rows"], r["first_begin"], r["last_begin"]))
    add(k, "begin строго возрастает, без повторов", bool(df["begin"].is_monotonic_increasing and not df["begin"].duplicated().any()))
    add(k, "все бары — в дне d, без пропусков в ценах", bool((df["begin"].dt.normalize() == pd.Timestamp(day)).all() and not df[X.PRICE].isna().any().any()))
    due = X.main_due(day, r["delay_min"]) if kind == "main" else X.full_due(day)
    add(k, f"запись по часам не раньше {due}", dt.datetime.fromisoformat(r["loaded_at"]) >= due)
    if kind == "main":
        add(k, "main: есть бар 18:40, нет баров после 18:50", X.has_need_bar(df, day) and bool((df["begin"] <= pd.Timestamp(f"{day} {X.MAIN_END}")).all()))


def _overlap_checks(r, df, add, fwd):
    day = dt.date.fromisoformat(r["day"])
    if day > X.FWD_LAST or not fwd(r["secid"]).exists():
        return
    ref = X.day_bars(pd.read_parquet(fwd(r["secid"])), day)
    d = X.diff_frames(df, X.main_part(ref, day) if r["kind"] == "main" else ref)
    add(f"{r['secid']} {r['day']} {r['kind']}", f"перекрытие с data/fwd побарно, все столбцы {d[:2] if d else ''}", not d)


def check(out=X.OUT, fwd=X.fwd_path):
    rows, res = [], []
    add = lambda item, what, ok: res.append((item, what, "OK" if ok else "FAIL"))  # noqa: E731
    if not out.is_dir():
        add("каталог", f"{out} существует", False)
        return res
    try:
        rows, raw = X.manifest_read(out)
    except (ValueError, OSError) as e:
        add("manifest", f"читается: {e}", False)
        return res
    prev, ok = X.EMPTY_SHA, True
    for i, r in enumerate(rows):
        ok &= set(r) == set(X.KEYS) and r["prev"] == prev and r["secid"] in X.INSTRUMENTS and r["kind"] in ("main", "full")
        prev = X.sha_bytes(("".join(l + "\n" for l in raw.decode("utf-8").splitlines()[: i + 1])).encode("utf-8"))
    add("manifest", f"{len(rows)} строк; ключи полны, цепочка prev-sha цела (дописывание без правок)", ok)
    keys = [(r["secid"], r["day"], r["kind"]) for r in rows]
    add("manifest", "пара (secid, день, вид) не повторяется", len(keys) == len(set(keys)))
    listed = set()
    for r in rows:
        p = X.day_path(out, r["secid"], dt.date.fromisoformat(r["day"]), r["kind"])
        listed.add(p)
        k = f"{r['secid']} {r['day']} {r['kind']}"
        add(k, "файл есть", p.exists())
        if not p.exists():
            continue
        add(k, "sha256 файла = манифест", X.sha_bytes(p.read_bytes()) == r["sha256"])
        df = pd.read_parquet(p)
        _row_checks(r, df, add)
        _overlap_checks(r, df, add, fwd)
    for k in {(r["secid"], r["day"]) for r in rows}:  # парные файлы дня согласованы
        pm, pf = (X.day_path(out, k[0], dt.date.fromisoformat(k[1]), v) for v in ("main", "full"))
        if pm.exists() and pf.exists():
            d = X.diff_frames(pd.read_parquet(pm), X.main_part(pd.read_parquet(pf), dt.date.fromisoformat(k[1])))
            add(f"{k[0]} {k[1]}", "main == full[begin ≤ 18:50]", not d)
    extra = [p for p in out.rglob("*") if p.is_file() and p not in listed and p.name not in ("manifest.jsonl", ".lock")]
    add("каталог", f"файлов вне манифеста (в т.ч. tmp): {len(extra)} {[str(p.relative_to(out)) for p in extra[:5]]}", not extra)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default=str(X.OUT))
    a = ap.parse_args(argv)
    res = check(Path(a.out))
    bad = [r for r in res if r[2] == "FAIL"]
    print(f"проверок {len(res)}; FAIL {len(bad)}")
    for r in bad[:40]:
        print("FAIL", *r[:2])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
