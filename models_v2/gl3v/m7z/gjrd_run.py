"""Бегун дневного GJR (Ж-312 Р2-M7): register (до счёта) · main --scope dev|full.

python3 -m models_v2.gl3v.m7z.gjrd_run register
python3 -m models_v2.gl3v.m7z.gjrd_run main --scope dev|full      # 4 процесса, по одному потоку
Отчёт и проверка — `gjr_daily.py --write | --check`; заморозка — `gjr_freeze.py`.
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

import pandas as pd  # noqa: E402

from models_v2.gl3v.common import data as D  # noqa: E402
from models_v2.gl3v.common import reestr  # noqa: E402

from . import gjr_close_fit as F  # noqa: E402
from . import gjr_close_run as R  # noqa: E402
from . import gjrd_fit as DF  # noqa: E402
from ..m7 import gjr, spec  # noqa: E402

HERE = Path(__file__).resolve()
OUT, DOC = spec.OUT, R.DOC
CARD = DOC / "GJR_DAILY.md"
IDS = {"dev": "M7z.GJRD.dev", "full": "M7z.GJRD.full"}
NOTE = "Ж-312 Р2-M7 (условие 5, толкование (21)): дневной GJR(1,1) как проверка улучшения основной строки; исследовательский результат; не кандидат главы"
CALC_FILES = ("gjrd_fit.py", "gjrd_run.py")
POOLS = 4


def calc_sha() -> str:
    """sha кода, влияющего на ряды: замыкание модулей счёта по импортам (отчёт и тесты не входят)."""
    return R.sha_of_v1(R.closure([HERE.parent / n for n in CALC_FILES]))


def params(scope: str) -> dict:
    return {"kind": "daily", "scope": scope, "scale": "O", "steps": F.STEPS[scope], "window": "expanding", "pairs": "t+ <= 31.12.(Y-1)",
            "bars": "bars_10m_full, все бары; r_day = сумма r баров по датам панели (бары вне панели -> следующая дата), артефакт 20000 б.п. := 0",
            "model": "GJR(1,1,1) normal zero-mean arch maxiter 500, fit once per step", "convergence": "gjr_close_fit.fit_checked, starts " + repr(F.STARTS),
            "fallback": "последний допустимый шаг бумаги; нет — строк нет", "forecast": "E sigma2_{N+h} = V + pi^(h-1)(s_{N+1} - V), /1e8, без калибровки уровня"}


def params_sha(scope: str) -> str:
    card = hashlib.sha256(CARD.read_bytes()).hexdigest()
    return hashlib.sha256((card + json.dumps(params(scope), sort_keys=True, default=str)).encode()).hexdigest()


def register() -> None:
    for scope, sid in IDS.items():
        for h in spec.HORIZONS:
            reestr.register(sid, "M7", "c2", scope, calc_sha(), params_sha(scope), note=NOTE, h=h)


def guard(scope: str) -> None:
    """Счёт запрещён без регистрации на все h и при несовпадении code_sha/params_sha с реестром."""
    sid = IDS[scope]
    rows = [r for r in reestr.read() if r["kind"] == "reg" and r["id"] == sid]
    if {r["h"] for r in rows} != {str(h) for h in spec.HORIZONS}:
        raise SystemExit(f"{sid}: не зарегистрирован на все h — счёт запрещён")
    if any(r["code_sha"] != calc_sha() or r["params_sha"] != params_sha(scope) for r in rows):
        raise SystemExit(f"{sid}: code_sha или params_sha реестра != текущему")


def finish(scope: str, h: int, fr: pd.DataFrame, panel: pd.DataFrame, none_cells: set) -> pd.DataFrame:
    """Ряд на ключах пар панели (годы шагов); пропуск прогноза допустим только в ячейке (бумага, год) со status = none."""
    pr = D.pairs(panel, h)
    pr = pr[pr["date"].dt.year.isin(F.STEPS[scope])][["date", "ticker", "y", "tp"]].rename(columns={"tp": "t_plus"})
    out = pr.merge(fr[["date", "ticker", "step", "f"]], on=["date", "ticker"], how="left", validate="one_to_one")
    miss = out["f"].isna()
    unexpected = [(t, d.year) for t, d in zip(out.loc[miss, "ticker"], out.loc[miss, "date"]) if (t, d.year) not in none_cells]
    if unexpected or not (out.loc[~miss, "f"] > 0).all():
        raise SystemExit(f"дневной GJR {scope} h={h}: нет прогноза вне ячеек status=none ({len(unexpected)}) или f <= 0")
    out = out[~miss].sort_values(["ticker", "date"]).reset_index(drop=True)
    out["step"] = out["step"].astype(int)
    out.to_parquet(OUT / f"M7-GJRD-{scope}_h{h}.parquet", index=False)
    try:
        reestr.record(IDS[scope], R.d1_dev(out), h=h)
    except reestr.RegistryError as e:
        print("реестр:", e)
    return out


def _ticker(a):
    tk, scope, days = a
    r = DF.daily_returns(gjr.load_bars(tk, scope), days)
    rows, flags = DF.ticker_rows(r, tk, F.STEPS[scope])
    return rows, flags


def run_main(scope: str) -> None:
    guard(scope)
    panel = D.load(scope)
    jobs = [(tk, scope, g["date"].to_numpy()) for tk, g in panel.groupby("ticker")]
    with Pool(POOLS) as pool:
        res = []
        for rows, flags in pool.imap_unordered(_ticker, jobs):
            print("GJRD", scope, flags["ticker"].iloc[0], flush=True)
            res.append((rows, flags))
    fl = pd.concat([f for _, f in res]).sort_values(["ticker", "step"]).reset_index(drop=True)
    fl.to_csv(OUT / f"M7-GJRD-{scope}_steps.csv", index=False)
    none = {(r.ticker, int(r.step)) for r in fl.itertuples() if r.status == "none"}
    allr = pd.concat([r for r, _ in res if len(r)])
    for h in spec.HORIZONS:
        out = finish(scope, h, allr.rename(columns={f"f{h}": "f"}), panel, none)
        print("GJRD", scope, h, len(out), "D1 dev", round(R.d1_dev(out), 5), flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "main"])
    ap.add_argument("--scope", default="dev", choices=["dev", "full"])
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    register() if a.cmd == "register" else run_main(a.scope)
    return 0


if __name__ == "__main__":
    sys.exit(main())
