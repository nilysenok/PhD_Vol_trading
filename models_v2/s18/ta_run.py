"""S-TA-RUN (`S_TA_SPEC.md`, разд. 2, 9, 10): прогон рядов S-TA / S-TAC / S-TAX / S-TAP; первым — S-TA1 (код TA, a ≡ 1) и его вложение в `rck.parquet` побитно (R.G2).
Реальная RV читается здесь (`ta_core.inputs(rv=True)`) — после регистрации и допуска TA-SYN. Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. QLIKE и сравнения рядов не считаются (лист TA-EVAL).
Публичное API:
- `NAMES` = {"ta": "TA", "tac": "TAC", "tax": "TAX", "tap": "TAP"}; `OUT` = data/regen/harj_struct/TA; `COLS` — колонки выхода; `LIMIT` = 600 с на ряд (стоп-правило).
- `RCK_SHA16`, `rck_sha()`; `gate()`: отказ (SystemExit) до чтения RV, если нет `S.TA.SYN` с допуском, нет `S.TA.registered`, `ta_reg.check()` не пуст, id не в реестре или sha `rck.parquet` ≠ RCK_SHA16.
- `nest_bad(ser, rck, inp) -> list`: S-TA1 против rck — π, X1, F побитно; d, t_plus, rv побитно (TA-M7: sha `rck.parquet`).
- `frame(kind, inp, ser) -> DataFrame` (колонки COLS); `compute(kind, inp) -> DataFrame` — боевой путь `ta_core.series` над реальной RV.
- `run(which)`: gate; TA1 проверяется в памяти до любой записи (провал — стоп, ничего не записано); ряды по очереди, атомарная запись, отказ перезаписи; sha `rck.parquet` до и после каждого ряда.
Запуск: `python3 -W ignore -m models_v2.s18.ta_run --run ta|tac|tax|tap|all | --check` (проверки — `ta_run_chk.py`, только чтение)."""
from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import ta_core as CORE
from models_v2.s18 import ta_reg as REG

ROOT, LIMIT = REG.ROOT, 600
OUT = REG.TA_DIR
RCK = Path(os.environ.get("TA_RCK", ROOT / "data/regen/harj_struct/R/rck.parquet"))
RCK_SHA16 = "97d6fff21834f09e"
NAMES = {"ta": "TA", "tac": "TAC", "tax": "TAX", "tap": "TAP"}
COLS = ["d", "t_plus", "rv", "C", "pi", "X1", "F", "alpha_N", "alpha_E", "alpha_eff_mean", "b", "abar_N", "abar_E"]


def rck_sha() -> str:
    return hashlib.sha256(RCK.read_bytes()).hexdigest()[:16]


def gate() -> None:
    cp = json.loads(REG.CKPT.read_text(encoding="utf-8"))
    if not REG.admitted(cp.get(REG.SYN)):
        raise SystemExit("ta_run: нет пройденного допуска %s — прогон отказан" % REG.SYN)
    if REG.KEY not in cp:
        raise SystemExit("ta_run: нет ключа %s — реестр до прогноза (№ 30), прогон отказан" % REG.KEY)
    bad = REG.check()
    if bad:
        raise SystemExit("ta_run: ta_reg --check: %s — прогон отказан" % "; ".join(bad))
    for i in REG.IDS:
        REG.require(i)
    if rck_sha() != RCK_SHA16:
        raise SystemExit("ta_run: sha256 rck.parquet %s ≠ %s (TA-M7) — прогон отказан" % (rck_sha(), RCK_SHA16))


def _same(a, b) -> bool:
    return np.asarray(a, float).tobytes() == np.asarray(b, float).tobytes()


def nest_bad(ser: dict, rck: pd.DataFrame, inp: dict) -> list:
    """Вложение S-TA1 ≡ S-RCK (R.G2): π, X1, F побитно; d, t_plus, rv побитно. Только сравнение."""
    if len(rck) != inp["n"]:
        return ["строк %d ≠ %d у rck" % (inp["n"], len(rck))]
    bad = []
    for name, got, col in (("pi", ser["pi"], "pi"), ("X1", ser["X1"], "X1_R"), ("F", ser["F"], "F")):
        if not _same(got, rck[col]):
            bad.append("%s ≠ rck.%s побитно" % (name, col))
    for c, got in (("d", inp["d"]), ("t_plus", inp["t_plus"]), ("rv", inp["rv"])):
        a, b = np.asarray(got), rck[c].to_numpy()
        if c != "rv":
            a, b = a.astype("datetime64[ns]"), b.astype("datetime64[ns]")
        if a.tobytes() != b.tobytes():
            bad.append("%s ≠ rck.%s побитно" % (c, c))
    return bad


def frame(inp: dict, ser: dict) -> pd.DataFrame:
    return pd.DataFrame(dict(d=inp["d"], t_plus=inp["t_plus"], rv=inp["rv"], C=inp["C"], pi=ser["pi"], X1=ser["X1"], F=ser["F"], alpha_N=ser["alpha"][:, 0], alpha_E=ser["alpha"][:, 1],
                             alpha_eff_mean=ser["alpha_eff"], b=ser["b"], abar_N=ser["abar"][:, 0], abar_E=ser["abar"][:, 1]))[COLS]


def compute(kind: str, inp: dict) -> pd.DataFrame:
    """Боевой путь: `ta_core.series` над реальной RV (inp["rv"]) и замороженными M, C."""
    return frame(inp, CORE.series(kind, inp["rv"], inp=inp))


def _alarm(*_):
    raise SystemExit("ta_run: ряд считается дольше %d с — стоп, доклад дирижёру" % LIMIT)


def run(which: str) -> dict:
    gate()
    names = list(NAMES) if which == "all" else [which]
    for nm in names:
        if (OUT / ("%s.parquet" % nm)).exists():
            raise SystemExit("ta_run: %s уже есть — перезапись отказана" % (OUT / ("%s.parquet" % nm)))
    rck, inp, info = pd.read_parquet(RCK), CORE.inputs(rv=True), {}
    bad = nest_bad(CORE.series("TA1", inp["rv"], inp=inp), rck, inp)
    if bad:
        raise SystemExit("ta_run: S-TA1 не вложен в S-RCK (R.G2) — стоп, разбор до причины, ничего не записано: %s" % "; ".join(bad))
    print("S-TA1 = S-RCK побитно (pi, X1_R, F; d, t_plus, rv); sha rck %s" % rck_sha(), flush=True)
    for nm in names:
        p, before = OUT / ("%s.parquet" % nm), rck_sha()
        OUT.mkdir(parents=True, exist_ok=True)
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(LIMIT)
        t0 = time.time()
        try:
            df = compute(NAMES[nm], inp)
        finally:
            signal.alarm(0)
        if rck_sha() != before or before != RCK_SHA16:
            raise SystemExit("ta_run: rck.parquet изменился во время прогона (TA-M7) — стоп, ничего не записано")
        if not (np.isfinite(df["F"]).all() and (df["F"] > 0).all()):
            raise SystemExit("ta_run: %s: F не конечен или не положителен — стоп, файл не записан" % nm)
        tmp = p.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(p)
        info[nm] = dict(sec=round(time.time() - t0, 1), n=len(df), sha=hashlib.sha256(p.read_bytes()).hexdigest()[:16])
        print(nm, info[nm], flush=True)
    return info


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) == 2 and a[0] == "--run" and (a[1] in NAMES or a[1] == "all"):
        run(a[1])
        return 0
    if len(a) == 1 and a[0] == "--check":
        from models_v2.s18 import ta_run_chk as chk
        return chk.main()
    print("usage: python3 -W ignore -m models_v2.s18.ta_run --run ta|tac|tax|tap|all | --check")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
