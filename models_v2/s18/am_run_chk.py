"""Проверки листа AM-REG/RUN (R.G2). Только чтение: sha256 `rck.parquet`, выходов AM/*.parquet, реестра и CHECKPOINT до и после (AM-M8).
`--check-nest` / `--check`: sha `rck.parquet` = 97d6fff21834f09e…; S-AMT против rck (λ*, w строго по всем месяцам; F, C, π ≤ 1e-8; до включения F побитно);
остальные имеющиеся ряды — те же даты, rv, F0-часть до включения, F > 0; `am_reg.check()` пуст; контроль чувствительности: порченая копия S-AMT обязана не пройти вложение."""
from __future__ import annotations

import hashlib
import sys

import numpy as np
import pandas as pd

from models_v2.s18 import am_reg as REG
from models_v2.s18 import am_run as RUN


def _hashes() -> dict:
    ps = [REG.CKPT, REG.TRIALS, RUN.RCK, *sorted(RUN.OUT.glob("*.parquet"))]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in ps if p.exists()}


def check() -> list:
    bad = []
    if RUN.rck_sha() != RUN.RCK_SHA16:
        bad.append("sha256 rck.parquet %s ≠ %s (AM-M5)" % (RUN.rck_sha(), RUN.RCK_SHA16))
    bad += ["am_reg: " + b for b in REG.check()]
    rck = pd.read_parquet(RUN.RCK)
    p = RUN.OUT / "amt.parquet"
    if not p.exists():
        return bad + ["нет %s — вложение S-AMT ≡ S-RCK не проверить" % p]
    amt = pd.read_parquet(p)
    nb = RUN.nest_bad(amt, rck)
    bad += ["amt: " + b for b in nb]
    print("S-AMT против rck: строк %d; месяцев переоценки %d; расхождений %d" % (len(amt), amt["refit_R"].dropna().nunique(), len(nb)))
    act = amt["active"].to_numpy(bool)
    for rel in (1e-7, 1e-6):     # между допуском 1e-8 и 1e-6; порча только на активных днях (до включения ловит побитная сверка)
        pert = amt.copy()
        f = pert["F"].to_numpy(float).copy()
        f[act] *= 1.0 + rel
        pert["F"] = f
        if not any(b.startswith("F: отн.") for b in RUN.nest_bad(pert, rck)):
            bad.append("проверка слепая: порча F на активных днях на %.0e не ловится допуском %.0e" % (rel, RUN.REL))
    for nm in ("am", "amx", "amp"):
        q = RUN.OUT / ("%s.parquet" % nm)
        if not q.exists():
            continue
        df = pd.read_parquet(q)
        off = ~rck["active"].to_numpy(bool)
        if len(df) != len(rck) or df["F"].to_numpy()[off].tobytes() != rck["F"].to_numpy()[off].tobytes():
            bad.append("%s: до включения F ≠ rck.F побитно или строк ≠ %d" % (nm, len(rck)))
        elif not (np.isfinite(df["F"]).all() and (df["F"] > 0).all()):
            bad.append("%s: F не положителен" % nm)
        for c in ("d", "t_plus", "rv"):
            a, b = df[c].to_numpy(), rck[c].to_numpy()
            if c != "rv":
                a, b = a.astype("datetime64[ns]"), b.astype("datetime64[ns]")
            if len(a) == len(b) and a.tobytes() != b.tobytes():
                bad.append("%s: %s ≠ rck побитно" % (nm, c))
        print("%s: строк %d; до включения F = rck.F побитно" % (nm, len(df)))
    return bad


def main(flag: str) -> int:
    before = _hashes()
    bad = check()
    if _hashes() != before:
        bad.append("проверка изменила файлы (AM-M8)")
    print("check-nest %s" % ("ok" if not bad else "FAIL " + "; ".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "--check-nest"))
