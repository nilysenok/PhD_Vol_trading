"""Бегун листа Р3-GJR (Ж-313): register (до счёта) · sym --scope dev|full · k2 · freeze-ключи.

python3 -W ignore -m models_v2.gl3v.m7z.gjr3_run register
python3 -W ignore -m models_v2.gl3v.m7z.gjr3_run sym --scope dev|full   # GARCH(1,1), 3 процесса по одному потоку
python3 -W ignore -m models_v2.gl3v.m7z.gjr3_run k2                     # контроль к2 по сохранённым рядам GJRZ (dev и full)
Счёт без регистрации на все h и при несовпадении code_sha / params_sha с реестром запрещён. Отчёт и проверка — `gjr3_report`.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.gl3v.common import data as D  # noqa: E402
from models_v2.gl3v.common import evalq, reestr  # noqa: E402

from . import gjr3_k2 as K2  # noqa: E402
from . import gjr3_sym as S  # noqa: E402
from . import gjr_close_fit as F  # noqa: E402
from . import gjr_close_run as R  # noqa: E402
from ..m7 import spec  # noqa: E402

HERE = Path(__file__).resolve()
OUT = spec.OUT
DOC = R.DOC
CARD = DOC / "GJR3_CARD.md"
IDS = {"sym": {"dev": "M7r3.GARCHS.dev", "full": "M7r3.GARCHS.full"}, "k2": {"dev": "M7r3.GJRZ.k2.dev", "full": "M7r3.GJRZ.k2.full"}}
NOTE = "Ж-313 Р3-GJR: упрощение GJR (симметричный GARCH(1,1)) и контроль к2 для GJRZ; исследовательский результат"
CALC_FILES = ("gjr3_sym.py", "gjr3_k2.py", "gjr3_run.py")
K2_CSV = OUT / "M7-GJR3-K2.csv"
DEV_YEARS = tuple(range(2017, 2022))


def calc_sha() -> str:
    return R.sha_of_v1(R.closure([HERE.parent / n for n in CALC_FILES]))


def params(kind: str, scope: str) -> dict:
    if kind == "sym":
        return {"kind": kind, "scope": scope, "steps": F.STEPS[scope], "model": "GARCH(1,1) o=0 normal zero-mean", "slots": "as GJRZ",
                "starts": F.STARTS, "fallback": "last permissible step of the ticker"}
    return {"kind": kind, "scope": scope, "ndraw": K2.NDRAW, "minlag": K2.MINLAG, "seed": K2.SEED0, "years": DEV_YEARS if scope == "dev" else None}


def params_sha(kind: str, scope: str) -> str:
    card = hashlib.sha256(CARD.read_bytes()).hexdigest()
    return hashlib.sha256((card + json.dumps(params(kind, scope), sort_keys=True, default=str)).encode()).hexdigest()


def register() -> None:
    for kind, d in IDS.items():
        for scope, sid in d.items():
            for h in spec.HORIZONS:
                reestr.register(sid, "M7", "r3", scope, calc_sha(), params_sha(kind, scope), note=NOTE, h=h)


def guard(kind: str, scope: str) -> None:
    sid = IDS[kind][scope]
    rows = [r for r in reestr.read() if r["kind"] == "reg" and r["id"] == sid]
    if {r["h"] for r in rows} != {str(h) for h in spec.HORIZONS}:
        raise SystemExit(f"{sid}: не зарегистрирован на все h — счёт запрещён")
    if any(r["code_sha"] != calc_sha() or r["params_sha"] != params_sha(kind, scope) for r in rows):
        raise SystemExit(f"{sid}: code_sha или params_sha реестра != текущему")


def n_own() -> int:
    """N программы по своему ключу: прежние + пары (id, h) реестра до последней регистрации СВОИХ id (GARCHS, GJRZ.k2; не любых `M7r3.*`: № 219 б) включительно."""
    mine = {i for d in IDS.values() for i in d.values()}
    rows, last = reestr.read(), -1
    for i, r in enumerate(rows):
        if r["kind"] == "reg" and r["id"] in mine:
            last = i
    if last < 0:
        raise SystemExit("нет регистрации своих id GJR3")
    pairs = {(r["id"], r.get("h")) for r in rows[:last + 1] if r["kind"] == "reg" and r["scope"] in reestr.COUNTED_SCOPES}
    return len(pairs) + reestr.n_prior()


def _ticker(a):
    tk, scope = a
    b, rows, flags, last = F.load(tk, scope), [], [], None
    for Y in F.STEPS[scope]:
        out, flag, last = S.step_rows(b, tk, Y, last)
        flags.append(flag)
        if out is not None:
            rows.append(out)
    return tk, pd.concat(rows), pd.DataFrame(flags)


def _d1(fr: pd.DataFrame) -> float:
    L = evalq.align({"x": fr[["date", "ticker"]].assign(rv=fr["y"], f=fr["f"])})
    return float(evalq.d1(L, ["x"], years=DEV_YEARS).iloc[0])


def finish_frame(fr: pd.DataFrame, panel: pd.DataFrame, none_cells: set, scope: str, h: int) -> pd.DataFrame:
    """Ряд на ключах пар панели (годы шагов); пропуск прогноза допустим только в ячейке (бумага, год) со status = none."""
    pr = D.pairs(panel, h)
    pr = pr[pr["date"].dt.year.isin(F.STEPS[scope])][["date", "ticker", "y", "tp"]].rename(columns={"tp": "t_plus"})
    out = pr.merge(fr[["date", "ticker", "step", "f"]], on=["date", "ticker"], how="left", validate="one_to_one")
    miss = out["f"].isna()
    bad = [(t, d.year) for t, d in zip(out.loc[miss, "ticker"], out.loc[miss, "date"]) if (t, d.year) not in none_cells]
    if bad or not (out.loc[~miss, "f"] > 0).all():
        raise SystemExit(f"sym {scope} h={h}: нет прогноза вне ячеек status=none ({len(bad)}) или f <= 0")
    out = out[~miss].sort_values(["ticker", "date"]).reset_index(drop=True)
    out["step"] = out["step"].astype(int)
    return out


def run_sym(scope: str) -> None:
    guard("sym", scope)
    with Pool(3) as pool:
        res = list(pool.imap_unordered(_ticker, [(t, scope) for t in D.TICKERS]))
    fl = pd.concat([f for _, _, f in res]).sort_values(["ticker", "step"]).reset_index(drop=True)
    fl.to_csv(OUT / f"M7-GJR3-SYM-{scope}_steps.csv", index=False)
    none = {(r.ticker, int(r.step)) for r in fl.itertuples() if r.status == "none"}
    allr, panel = pd.concat([r for _, r, _ in res]), D.load(scope)
    for h in spec.HORIZONS:
        out = finish_frame(allr.rename(columns={f"f{h}": "f"}), panel, none, scope, h)
        out.to_parquet(OUT / f"M7-GJR3-SYM-{scope}_h{h}.parquet", index=False)
        reestr.record(IDS["sym"][scope], _d1(out), h=h)
        print("SYM", scope, h, len(out), "D1 dev", round(_d1(out), 5), flush=True)


def run_k2() -> None:
    rows = []
    for scope in ("dev", "full"):
        guard("k2", scope)
        for h in spec.HORIZONS:
            fr = pd.read_parquet(OUT / f"M7-GJRZ-{scope}_h{h}.parquet").rename(columns={"y": "rv"})[["date", "ticker", "rv", "f"]]
            fr["date"] = pd.to_datetime(fr["date"])
            yrs = DEV_YEARS if scope == "dev" else tuple(range(2017, 2026))
            r = K2.run(fr, yrs, h)
            rows.append({"scope": scope, "h": h, "draw": 0, "m17": r["m17_real"], "p": r["p"]})
            rows += [{"scope": scope, "h": h, "draw": k + 1, "m17": v, "p": np.nan} for k, v in enumerate(r["m17_shift"])]
            reestr.record(IDS["k2"][scope], r["mean"], h=h)
            print("K2", scope, h, "real", round(r["m17_real"], 4), "shift mean", round(r["mean"], 4), "p", r["p"], flush=True)
    pd.DataFrame(rows).to_csv(K2_CSV, index=False, float_format="%.12g")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "sym", "k2"])
    ap.add_argument("--scope", default="dev", choices=["dev", "full"])
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    {"register": register, "k2": run_k2}.get(a.cmd, lambda: run_sym(a.scope))()
    return 0


if __name__ == "__main__":
    sys.exit(main())
