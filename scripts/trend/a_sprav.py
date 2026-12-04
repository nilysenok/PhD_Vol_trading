#!/usr/bin/env python3
"""Л9: подход A (S3, S4, daily) — выбранные параметры и справочные перезапуски.

  --run ВАРИАНТ [--tickers A,B] [--workers N<=2]   счёт A кодом c22a4b367 с заплатой варианта (с --tickers — без записи)
  --opyt                                           опыт с порчей цен (a_sprav_opyt)
  --report                                         пишет A_SPRAV.md и svod.csv из выходов
  --check                                          ничего не пишет: sha выходов, диффы, база == сохранённое, A_SPRAV.md == пересборка
Варианты: baza, do_goda_Y, kom_005, do_goda_Y_kom_005. moex_volatility не правится; walkforward_v4/ не пишется.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd  # noqa: E402
import a_sprav_lib as A  # noqa: E402
import a_sprav_opyt as O  # noqa: E402

PL = A.PL
KEYS = ["strategy", "approach", "ticker", "date"]
OUTS = ("daily_positions.parquet", "params.csv", "kod.diff")


def saved_a():
    s = PL.load_saved()
    return s[s["approach"] == "A"].reset_index(drop=True)


def exact_equal(new, old):
    """Побитное равенство позиций и доходностей A по ключу; возвращает (ok, сводка)."""
    m = new.merge(old, on=KEYS, how="outer", suffixes=("_n", "_o"), indicator=True)
    both = m[m["_merge"] == "both"]
    info = {"n_new": len(new), "n_old": len(old), "n_both": len(both), "only_new": int((m["_merge"] == "left_only").sum()),
            "only_old": int((m["_merge"] == "right_only").sum()), "dup_new": int(new.duplicated(KEYS).sum())}
    info["diff_pos"] = int((both["position_n"] != both["position_o"]).sum())
    info["diff_ret"] = int((both["daily_gross_return_n"] != both["daily_gross_return_o"]).sum())
    info["diff_year"] = int((both["test_year_n"] != both["test_year_o"]).sum())
    ok = info["only_new"] == info["only_old"] == info["dup_new"] == info["diff_pos"] == info["diff_ret"] == info["diff_year"] == 0
    return ok and info["n_new"] == info["n_old"], info


def _work(ticker):
    g = A._G
    t = time.time()
    rows, params = A.run_a(g["swf"], g["v4"], g["daily"], ticker)
    return ticker, rows, params, round(time.time() - t, 1)


def wf_digest():
    return hashlib.sha256(json.dumps(PL.dir_shas(PL.SAVED), sort_keys=True).encode()).hexdigest()


def cmd_run(a):
    v = a.run
    if v not in A.VARIANTS:
        raise SystemExit(f"вариант: один из {list(A.VARIANTS)}")
    tickers = a.tickers.split(",") if a.tickers else A.TICKERS
    before, started, t0 = wf_digest(), time.strftime("%Y-%m-%d %H:%M:%S"), time.time()
    with A.make_pool(v, a.workers) as pool:
        res = sorted(pool.imap_unordered(_work, tickers))
    wall = round(time.time() - t0, 1)
    for tk, rows, params, sec in res:
        print(f"{tk} {sec}s rows={len(rows)} param_records={len(params)}", flush=True)
    pos = PL.to_frame([r for x in res for r in x[1]]).sort_values(["strategy", "ticker", "date"]).reset_index(drop=True)
    pf = A.params_frame([p for x in res for p in x[2]]).sort_values(["strategy", "ticker", "test_year", "rank"]).reset_index(drop=True)
    print(f"wall {wall}s; walkforward_v4 sha до == после: {before == wf_digest()}")
    if before != wf_digest():
        raise SystemExit("ОШИБКА: walkforward_v4/ изменился")
    if v == "baza":
        old = saved_a()
        ok, info = exact_equal(pos, old[old["ticker"].isin(tickers)])
        print("база == сохранённое побитно:", ok, info)
        if not ok:
            raise SystemExit("СТОП: база не равна сохранённым позициям — разбор")
    if a.tickers:
        return 0
    d = A.OUT / v
    d.mkdir(parents=True, exist_ok=True)
    pos.to_parquet(d / OUTS[0], index=False)
    pf.to_csv(d / OUTS[1], index=False)
    (d / OUTS[2]).write_text(A.make_diff(v))
    man = {"variant": v, "commit": A.COMMIT, "patches": list(A.VARIANTS[v]), "comm_selection": A.COMM_SEL[v],
           "cutoff": str(PL.CUTOFF.date()), "workers": a.workers, "started": started, "wall_sec": wall,
           "sec_by_ticker": {x[0]: x[3] for x in res}, "walkforward_v4_digest": before,
           "sha256": {n: A.sha(d / n) for n in OUTS},
           "code_sha256": {"strategies_walkforward_v4.py[patched]": hashlib.sha256(A.patched_source(v).encode()).hexdigest()},
           "data_sha256": {"ohlcv_daily_full.parquet": A.sha(A.DATA / "ohlcv_daily_full.parquet")}}
    if v == "baza":
        man["equals_saved_bitwise"] = info
    (d / "manifest.json").write_text(json.dumps(man, indent=1))
    return 0


def cmd_check():
    bad = []
    for v in A.VARIANTS:
        d = A.OUT / v
        mf = d / "manifest.json"
        if not mf.exists():
            bad.append(f"{v}: нет manifest.json")
            continue
        man = json.loads(mf.read_text())
        for n in OUTS:
            if not (d / n).exists() or A.sha(d / n) != man["sha256"].get(n):
                bad.append(f"{v}: sha {n} не совпал с манифестом")
        if (d / "kod.diff").exists() and (d / "kod.diff").read_text() != A.make_diff(v):
            bad.append(f"{v}: kod.diff не равен диффу заплат")
        if man["walkforward_v4_digest"] != wf_digest():
            bad.append(f"{v}: walkforward_v4/ отличается от снимка при счёте")
        if man["patches"] != list(A.VARIANTS[v]) or man["comm_selection"] != A.COMM_SEL[v]:
            bad.append(f"{v}: манифест не соответствует заявленному варианту")
    if not bad:
        pos = pd.read_parquet(A.OUT / "baza" / OUTS[0])
        ok, info = exact_equal(pos, saved_a())
        if not ok:
            bad.append(f"baza != сохранённое: {info}")
        m = A.OUT / "opyt_meta.json"
        if not m.exists() or json.loads(m.read_text())["csv_sha256"] != A.sha(O.CSV):
            bad.append("opyt.csv: sha не совпал с opyt_meta.json")
        else:
            md, svod = A.render()
            if (A.OUT.parent / "A_SPRAV.md").read_text() != md:
                bad.append("A_SPRAV.md не равен пересборке из выходов")
            if (A.OUT / "svod.csv").read_text() != svod:
                bad.append("svod.csv не равен пересборке из выходов")
    print("OK" if not bad else "FAIL\n" + "\n".join(bad))
    return 0 if not bad else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--opyt", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--tickers")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.check:
        return cmd_check()
    if a.run:
        return cmd_run(a)
    if a.opyt:
        print(O.summary(O.run(a.workers)).to_string())
        return 0
    if a.report:
        md, svod = A.render()
        (A.OUT.parent / "A_SPRAV.md").write_text(md)
        (A.OUT / "svod.csv").write_text(svod)
        return 0
    ap.error("нужен --run, --opyt, --report или --check")


if __name__ == "__main__":
    sys.exit(main() or 0)
