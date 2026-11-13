"""S-AM-RUN (`S_AM_SPEC.md`, разд. 2, 9, 10): прогон четырёх рядов S-AMT / S-AM / S-AMX / S-AMP (RV t⁺ читается здесь впервые — после регистрации и допуска AM-SYN).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. QLIKE и сравнения рядов не считаются (лист AM-EVAL).
Публичное API:
- `NAMES` = {"amt": "AMT", "am": "AM", "amx": "AMX", "amp": "AMP"} (порядок = порядок прогона: первым S-AMT); `OUT` = data/regen/harj_struct/AM; `LIMIT` = 120 с на ряд (стоп-правило разд. 11.2).
- `RCK_SHA16` = sha256[:16] `rck.parquet`; `rck_sha()`.
- `gate()`: отказ (SystemExit), если нет `S.AM.SYN` с допуском, нет `S.AM.registered` или `am_reg.check()` не пуст; вызывается ДО чтения RV.
- `nest_bad(df, rck) -> list`: S-AMT против rck — λ* и w_* строго равны во всех месяцах, F, C, π ≤ 1e-8 отн., до включения F побитно; d, t_plus, rv побитно.
- `run_one(kind) -> DataFrame`: `am_walk.ctx(kind)` + `am_walk.walk(kind, ctx)` (реальная RV); `run(which)`: ряды по очереди (1 процесс, 1 поток torch), запись `*.parquet` атомарно, отказ перезаписи;
  S-AMT проверяется на вложение В ПАМЯТИ до записи (провал — стоп, ничего не записано); остальные ряды — только если `amt.parquet` есть и вложение его проходит; sha `rck.parquet` до и после каждого ряда.
Запуск: `python3 -W ignore -m models_v2.s18.am_run --run amt|am|amx|amp|all | --check | --check-nest` (проверки — `am_run_chk.py`, только чтение)."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import am_reg as REG

torch.set_num_threads(1)
ROOT, LIMIT = REG.ROOT, 120
OUT = REG.AM_DIR
RCK = Path(os.environ.get("AM_RCK", ROOT / "data/regen/harj_struct/R/rck.parquet"))
RCK_SHA16 = "97d6fff21834f09e"
NAMES = {"amt": "AMT", "am": "AM", "amx": "AMX", "amp": "AMP"}
REL = 1e-8


def rck_sha() -> str:
    return hashlib.sha256(RCK.read_bytes()).hexdigest()[:16]


def gate() -> None:
    cp = json.loads(REG.CKPT.read_text(encoding="utf-8"))
    if not REG.admitted(cp.get(REG.SYN)):
        raise SystemExit("am_run: нет пройденного допуска %s — прогон отказан" % REG.SYN)
    if REG.KEY not in cp:
        raise SystemExit("am_run: нет ключа %s — реестр до прогноза (№ 30), прогон отказан" % REG.KEY)
    bad = REG.check()
    if bad:
        raise SystemExit("am_run: am_reg --check: %s — прогон отказан" % "; ".join(bad))
    for i in REG.IDS:
        REG.require(i)
    if rck_sha() != RCK_SHA16:
        raise SystemExit("am_run: sha256 rck.parquet %s ≠ %s (AM-M5) — прогон отказан" % (rck_sha(), RCK_SHA16))


def _rel(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))) if len(a) else 0.0


def nest_bad(df: pd.DataFrame, rck: pd.DataFrame) -> list:
    """Вложение S-AMT ≡ S-RCK (R.G2); только сравнение, ничего не пишет."""
    if len(df) != len(rck):
        return ["строк %d ≠ %d у rck" % (len(df), len(rck))]
    bad = []
    for c in ("d", "t_plus", "rv"):
        a, b = df[c].to_numpy(), rck[c].to_numpy()
        if c != "rv":
            a, b = a.astype("datetime64[ns]"), b.astype("datetime64[ns]")
        if a.tobytes() != b.tobytes():
            bad.append("%s ≠ rck побитно" % c)
    exact = ["lam"] + [c for c in rck.columns if c.startswith("w_")]
    for c in exact:
        if c not in df.columns or not np.array_equal(df[c].to_numpy(float), rck[c].to_numpy(float), equal_nan=True):
            bad.append("%s ≠ rck строго (λ* / w во всех месяцах)" % c)
    for c in ("F", "C", "pi"):
        r = _rel(df[c], rck[c])
        if not r <= REL:
            bad.append("%s: отн. расхождение %.3g > %.0e" % (c, r, REL))
    off = ~rck["active"].to_numpy(bool)
    if not np.array_equal(df["active"].to_numpy(bool), ~off) or df["F"].to_numpy()[off].tobytes() != rck["F"].to_numpy()[off].tobytes():
        bad.append("до включения F ≠ rck.F побитно")
    if not np.array_equal(pd.to_datetime(df["refit_R"]).dropna().unique(), pd.to_datetime(rck["refit_R"]).dropna().unique()):
        bad.append("месяцы переоценки ≠ rck")
    return bad


def run_one(kind: str) -> pd.DataFrame:
    from models_v2.s18 import am_walk as W     # API разд. 10: ctx(kind, rv=None), walk(kind, ctx)
    return W.walk(kind, W.ctx(kind))


def _alarm(*_):
    raise SystemExit("am_run: ряд считается дольше %d с — стоп, доклад дирижёру" % LIMIT)


def run(which: str) -> dict:
    gate()
    names = list(NAMES) if which == "all" else [which]
    rck, info = pd.read_parquet(RCK), {}
    for nm in names:
        p, before = OUT / ("%s.parquet" % nm), rck_sha()
        if p.exists():
            raise SystemExit("am_run: %s уже есть — перезапись отказана" % p)
        if nm != "amt" and (not (OUT / "amt.parquet").exists() or nest_bad(pd.read_parquet(OUT / "amt.parquet"), rck)):
            raise SystemExit("am_run: S-AMT не записан или не вложен в S-RCK — ряд %s отказан" % nm)
        OUT.mkdir(parents=True, exist_ok=True)
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(LIMIT)
        t0 = time.time()
        try:
            df = run_one(NAMES[nm])
        finally:
            signal.alarm(0)
        if nm == "amt":
            bad = nest_bad(df, rck)
            if bad:
                raise SystemExit("am_run: S-AMT не вложен в S-RCK (R.G2) — стоп, разбор до причины, файл не записан: %s" % "; ".join(bad))
        if rck_sha() != before or before != RCK_SHA16:
            raise SystemExit("am_run: rck.parquet изменился во время прогона (AM-M5) — стоп, ничего не записано")
        tmp = p.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(p)
        th = [c for c in df.columns if c in ("gam_c", "gam_p", "th_c0", "th_p0", "th_c1", "th_p1", "theta_q")]
        mo = df[df["active"]].groupby("refit_R")[th].first()
        info[nm] = dict(sec=round(time.time() - t0, 1), n=len(df), months=len(mo), share_theta=float((mo.abs().sum(axis=1) > 0).mean()) if len(mo) else float("nan"))
        print(nm, info[nm], flush=True)
    return info


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) == 2 and a[0] == "--run" and (a[1] in NAMES or a[1] == "all"):
        run(a[1])
        return 0
    from models_v2.s18 import am_run_chk as chk
    if len(a) == 1 and a[0] in ("--check", "--check-nest"):
        return chk.main(a[0])
    print("usage: python3 -W ignore -m models_v2.s18.am_run --run amt|am|amx|amp|all | --check | --check-nest")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
