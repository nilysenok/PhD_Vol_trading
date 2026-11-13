"""Проверки листа IV-REG/RUN (R.G2, R.G3). Только чтение: sha256 выходов IV/*.parquet, реестра и CHECKPOINT до и после.
`--check-pit` идёт боевым путём `iv_walk.walk`: на префиксе до конца месяца D RV пар t⁺ > D портится, строки месяца D сравниваются с сохранёнными; контрольная порча пар t⁺ ≤ D обязана менять выпуск (проверка не слепая)."""
from __future__ import annotations

import hashlib
import sys

import numpy as np
import pandas as pd

from models_v2.s18 import iv_data as DT
from models_v2.s18 import iv_reg as REG
from models_v2.s18 import iv_run as RUN
from models_v2.s18 import iv_walk as W
from models_v2.s18 import r_loss as RL

SEED_PIT, MONTHS = 20261113, 3


def _hashes() -> dict:
    ps = [REG.CKPT, REG.TRIALS, *sorted(RUN.OUT.glob("*.parquet"))]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in ps if p.exists()}


def _load() -> dict:
    return {nm: pd.read_parquet(RUN.OUT / ("%s.parquet" % nm)) for nm in RUN.NAMES}


def check() -> list:
    bad, rck = [], pd.read_parquet(DT.ROOT / DT.RCK)
    out = _load()
    for nm, df in out.items():
        if len(df) != 2198:
            bad.append("%s: строк %d ≠ 2198" % (nm, len(df)))
            continue
        for c in ("d", "t_plus", "rv"):
            a_, b_ = df[c].to_numpy(), rck[c].to_numpy()
            if c != "rv":     # метки времени — по значению в ns (единица хранения parquet может отличаться)
                a_, b_ = a_.astype("datetime64[ns]"), b_.astype("datetime64[ns]")
            if a_.tobytes() != b_.tobytes():
                bad.append("%s: %s ≠ rck побитно" % (nm, c))
        if df["F0"].to_numpy().tobytes() != rck["F"].to_numpy().tobytes():
            bad.append("%s: F0 ≠ rck.F побитно" % nm)
        off = ~df["active"].to_numpy()
        if df["F"].to_numpy()[off].tobytes() != rck["F"].to_numpy()[off].tobytes():
            bad.append("%s: до включения F ≠ rck.F побитно" % nm)
        first = df.loc[df["active"], "d"].min()
        if (df.loc[df["d"] < first, "active"]).any() or not ((df["d"] < first) == off).all():
            bad.append("%s: active не монотонна до включения" % nm)
        act = df[df["active"]]
        if not (np.isfinite(act["u_min"]).all() and (act["u_min"] > 0).all()):
            bad.append("%s: u_min ≤ 0 или не конечен" % nm)
        if not np.isfinite(df["F"]).all() or not (df["F"] > 0).all():
            bad.append("%s: F не положителен" % nm)
        print("%s: строк %d; первый выпуск %s; guard %d; min u %.4f" % (nm, len(df), first.date(), int(df["guard"].sum()), act["u_min"].min()))
    iv, ivc = out["iv"], out["ivc"]
    m = (iv["active"] & (iv["lam"] == 0.0)).to_numpy()
    if iv["F"].to_numpy()[m].tobytes() != ivc["F"].to_numpy()[m].tobytes():
        bad.append("λ* = 0: IV ≠ IVC побитно")
    print("λ* = 0 в днях месяца: %d дат; IV = IVC побитно: %s" % (m.sum(), not any("IVC побитно" in b for b in bad)))
    return bad


def check_pit() -> list:
    bad, out = [], _load()
    d, Phi = DT.phi_iv()
    rv, F0 = DT.y_f0()
    tp = pd.read_parquet(DT.ROOT / DT.RCK, columns=["t_plus"])["t_plus"].to_numpy("datetime64[ns]")
    starts = W.YA.month_starts(d) + [len(d)]
    act = [i for i in range(len(starts) - 1) if out["iv"]["active"].iloc[starts[i]]]
    pick = sorted(np.random.default_rng(SEED_PIT).choice(act, MONTHS, replace=False))
    cols = ["lnr", "a", "lam"] + [c for c in out["iv"].columns if c.startswith("theta_")]
    for i in pick:
        a, b = starts[i], starts[i + 1]
        D = np.datetime64(d[a])
        for nm, kind in RUN.NAMES.items():
            y = (rv / F0)[:b].copy()
            y[tp[:b] > D] *= 7.0                   # порча RV пар t⁺ > D (включая дни месяца D)
            df = W.walk(y, Phi[:b], kind, d[:b], tp[:b]).iloc[a:b]
            ref = out[nm].iloc[a:b]
            for c in cols:
                if df[c].to_numpy().tobytes() != ref[c].to_numpy().tobytes() and not np.allclose(df[c], ref[c], rtol=0, atol=0, equal_nan=True):
                    bad.append("%s, месяц %s: %s меняется от порчи RV пар t⁺ > D" % (nm, d[a].date(), c))
            if kind == "IV":                       # контроль чувствительности: порча пар t⁺ ≤ D обязана менять выпуск
                y2 = (rv / F0)[:b].copy()
                y2[tp[:b] <= D] *= 7.0
                df2 = W.walk(y2, Phi[:b], kind, d[:b], tp[:b]).iloc[a:b]
                if np.allclose(df2["lnr"], ref["lnr"], rtol=0, atol=0):
                    bad.append("проверка слепая: порча пар t⁺ ≤ D не меняет выпуск месяца %s" % d[a].date())
        print("месяц %s: 5 рядов, порча RV пар t⁺ > D выпуск не меняет" % d[a].date())
    return bad


def main(flag: str) -> int:
    before = _hashes()
    bad = (check if flag == "--check" else check_pit)()
    if _hashes() != before:
        bad.append("проверка изменила файлы (IV-M9)")
    print("check%s %s" % (flag[7:], "ok" if not bad else "FAIL " + "; ".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "--check"))
