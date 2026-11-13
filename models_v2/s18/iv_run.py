"""S-IV-RUN (`S_IV_SPEC.md`, разд. 11): прогон пяти рядов S-IV / S-IVC / S-IVL / S-IVP / S-IVF на сохранённых φ и F0 (RV t⁺ читается здесь впервые — после регистрации).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. QLIKE и сравнения рядов не считаются (лист IV-EVAL).
Публичное API:
- `NAMES` = {"iv": "IV", "ivc": "IVC", "ivl": "IVL", "ivp": "IVP", "ivf": "IVF"}; `OUT` = data/regen/harj_struct/IV; `LIMIT` = 300 с на ряд.
- `gate()`: отказ (SystemExit), если нет ключа `S.IV.SYN` с допуском, нет `S.IV.registered` или `iv_reg.check()` не пуст; вызывается ДО чтения RV.
- `run_one(name, d, Phi, y, F0, tp) -> DataFrame`: `iv_walk.walk` + колонки rv, F0, F = F0·exp(lnr); `run(which)`: ряды по очереди (1 процесс, 1 поток torch), запись `*.parquet` атомарно, отказ перезаписи.
Запуск: `python3 -W ignore -m models_v2.s18.iv_run --run iv|ivc|ivl|ivp|ivf|all | --check | --check-pit` (проверки — `iv_run_chk.py`, только чтение)."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
import json
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import iv_data as DT
from models_v2.s18 import iv_reg as REG
from models_v2.s18 import iv_walk as W

torch.set_num_threads(1)
ROOT, OUT, LIMIT = DT.ROOT, DT.ROOT / "data/regen/harj_struct/IV", 300
NAMES = {"iv": "IV", "ivc": "IVC", "ivl": "IVL", "ivp": "IVP", "ivf": "IVF"}


def gate() -> None:
    cp = json.loads(REG.CKPT.read_text(encoding="utf-8"))
    if not (cp.get(REG.SYN) or {}).get("admitted"):
        raise SystemExit("iv_run: нет пройденного допуска %s — прогон отказан" % REG.SYN)
    if REG.KEY not in cp:
        raise SystemExit("iv_run: нет ключа %s — реестр до прогноза (№ 30), прогон отказан" % REG.KEY)
    bad = REG.check()
    if bad:
        raise SystemExit("iv_run: iv_reg --check: %s — прогон отказан" % "; ".join(bad))
    for i in REG.IDS:
        REG.require(i)


def run_one(kind: str, d, Phi, y, F0, tp, rv=None) -> pd.DataFrame:
    df = W.walk(y, Phi, kind, d, tp)
    df.insert(2, "rv", y * F0 if rv is None else rv)
    df.insert(3, "F0", F0)
    df["F"] = F0 * np.exp(df["lnr"].to_numpy())
    return df


def _alarm(*_):
    raise SystemExit("iv_run: ряд считается дольше %d с — стоп" % LIMIT)


def run(which: str) -> dict:
    gate()
    names = list(NAMES) if which == "all" else [which]
    d, Phi = DT.phi_iv()
    rv, F0 = DT.y_f0()          # RV t⁺ — после регистрации
    tp = pd.read_parquet(ROOT / DT.RCK, columns=["t_plus"])["t_plus"].to_numpy("datetime64[ns]")
    y, info = rv / F0, {}
    for nm in names:
        p = OUT / ("%s.parquet" % nm)
        if p.exists():
            raise SystemExit("iv_run: %s уже есть — перезапись отказана" % p)
        OUT.mkdir(parents=True, exist_ok=True)
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(LIMIT)
        t0 = time.time()
        try:
            df = run_one(NAMES[nm], d, Phi, y, F0, tp, rv)
        finally:
            signal.alarm(0)
        tmp = p.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(p)
        mo = df[df["active"]].groupby("refit")[[c for c in df.columns if c.startswith("theta_")]].first()
        info[nm] = dict(sec=round(time.time() - t0, 1), n=len(df), months=len(mo), share_theta=float((mo.abs().sum(axis=1) > 0).mean()) if len(mo) else float("nan"),
                        guard=int(df["guard"].sum()), min_u=float(df.loc[df["active"], "u_min"].min()))
        print(nm, info[nm], flush=True)
    return info


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) == 2 and a[0] == "--run" and (a[1] in NAMES or a[1] == "all"):
        run(a[1])
        return 0
    from models_v2.s18 import iv_run_chk as chk
    if len(a) == 1 and a[0] in ("--check", "--check-pit"):
        return chk.main(a[0])
    print("usage: python3 -W ignore -m models_v2.s18.iv_run --run iv|ivc|ivl|ivp|ivf|all | --check | --check-pit")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
