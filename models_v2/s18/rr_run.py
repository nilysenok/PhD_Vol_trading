"""S-RR-RUN (Ж-273; `S_RR_SPEC.md` разд. 9, гейт U.G1): прогон четырёх рядов S-RRK, S-RRKl, S-RRKp, S-RRD и запись `data/regen/harj_struct/RR/{rrk,rrkl,rrkp,rrd}.parquet`.
Порядок отказов — все ДО первой записи: нет регистрации (`rr_reg.require` по каждому id, `rr_reg.check()` пуст); расхождение d, t_plus, rv с `R/rck.parquet` побитно (М2 на уровне выхода);
превышение времени (> 4× оценки разд. 10.1); существующий выход с иным содержимым; sha256 модулей замыкания (`r_*`, `cm_*`, `rd_*`, `rr_*`) до и после прогона не равны. Считаются все четыре ряда, затем пишутся.
API: `KINDS`, `OUTS`, `RR_DIR`; `build(kind, out) -> DataFrame`; `run(kind, write=True, out=RR_DIR)`; `run_all(out)`; `check()` (только читает; пересчитывает 3 первых активных месяца каждого ряда побитно); `check_archive()` (I.G2).
Запуск: python3 -W ignore -m models_v2.s18.rr_run --run all|rrk|rrkl|rrkp|rrd | --check | --check-archive"""
from __future__ import annotations

import contextlib
import hashlib
import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch  # noqa: F401  (torch раньше lightgbm / xgboost — класс № 152)

from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_walk as W
from models_v2.s18 import rr_reg as RG
from models_v2.s18 import rr_walk as RW

HERE = Path(__file__).parent
RR_DIR = RG.RR_DIR
KINDS = ("rrk", "rrkl", "rrkp", "rrd")
OUTS = {k: k + ".parquet" for k in KINDS}
ID = dict(zip(KINDS, RG.IDS))
LIMIT = {"rrk": 40.0, "rrkl": 40.0, "rrkp": 80.0, "rrd": 40.0}     # 4 × оценка разд. 10.1 (10 / 10 / 20 / 10 с), секунды
_TRUE = ("d", "t_plus", "rv")


def modules_sha() -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for g in ("r_*.py", "cm_*.py", "rd_*.py", "rr_*.py") for p in sorted(HERE.glob(g))}


def code_key() -> str:
    h = hashlib.sha256()
    for n in ("r_loss", "r_walk", "rd_walk", "rd_model", "cm_model", "cm_walk", "rr_data", "rr_walk"):
        h.update((HERE / (n + ".py")).read_bytes())
    return h.hexdigest()[:12]


def require_all(kinds=KINDS) -> None:
    """Регистрация до прогона: id в реестре и `rr_reg.check()` пуст (ключ S.RR.registered, статусы, времена)."""
    for k in kinds:
        RG.require(ID[k])
    bad = RG.check()
    if bad:
        raise SystemExit("реестр S-RR не готов: %s" % "; ".join(bad))


def same_as_rck(df: pd.DataFrame) -> list:
    rck = pd.read_parquet(W.R_DIR / "rck.parquet", columns=list(_TRUE))
    return [c for c in _TRUE if len(df) != len(rck) or not np.array_equal(df[c].to_numpy(), rck[c].to_numpy())]


def _quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def build(kind: str, out: Path = RR_DIR) -> pd.DataFrame:
    t0 = time.time()
    df = RW.assemble(kind, _quiet(RW.walk, kind, None, out / "_part" / ("%s_%s" % (kind, code_key()))))
    el = time.time() - t0
    print("%s: %d строк, %.0f с (предел %.0f с)" % (kind, len(df), el, LIMIT[kind]))
    if el > LIMIT[kind]:
        raise SystemExit("%s: %.0f с > 4× оценки (%.0f с) — стоп до записи" % (kind, el, LIMIT[kind]))
    bad = same_as_rck(df)
    if bad:
        raise SystemExit("%s: %s ≠ rck.parquet побитно — отказ до записи" % (kind, bad))
    return df


def store(kind: str, df: pd.DataFrame, out: Path = RR_DIR) -> None:
    p = out / OUTS[kind]
    if p.exists() and not W._same(pd.read_parquet(p), df):
        raise SystemExit("%s: существует и отличается от пересчёта — перезапись отказана" % p)
    tmp = out / (OUTS[kind] + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(p)


def run_all(kinds=KINDS, write: bool = True, out: Path = RR_DIR) -> dict:
    require_all(kinds)
    m0, dfs = modules_sha(), {}
    for k in kinds:
        dfs[k] = build(k, out)
    if modules_sha() != m0:
        raise SystemExit("sha256 модулей замыкания изменился за прогон — запись отказана")
    for k in kinds if write else ():     # перезапись с иным содержимым отказывается до первой записи
        p = out / OUTS[k]
        if p.exists() and not W._same(pd.read_parquet(p), dfs[k]):
            raise SystemExit("%s: существует и отличается от пересчёта — перезапись отказана" % p)
    for k in kinds if write else ():
        store(k, dfs[k], out)
    return dfs


def run(kind: str, write: bool = True, out: Path = RR_DIR) -> pd.DataFrame:
    return run_all((kind,), write, out)[kind]


def _hashes(out: Path = RR_DIR) -> dict:
    fs = [RG.TRIALS, RG.CKPT, *sorted(out.glob("*.parquet"))]
    return {str(p): RG._sha(p) for p in fs if p.exists()} | modules_sha()


def _check_month(kind: str, df: pd.DataFrame, a: int, b: int, res: dict) -> bool:
    form = RW.KINDS[kind][0]
    th = df[list(CM.NAMES[form])].to_numpy()[a:b]
    ok = np.array_equal(res["C"], df["C"].to_numpy()[a:b]) and all(np.array_equal(th[i], res["theta"]) for i in range(b - a))
    return ok and all(np.array_equal(np.asarray(res[q]), df[q].to_numpy()[a], equal_nan=True) for q in ("lam", "c", "m"))


def check(out: Path = RR_DIR) -> list:
    h0, bad = _hashes(out), RG.check()
    xd = pd.DatetimeIndex(RW.base()["x"]["d"])
    first = [a for a, b in W.month_bounds(RW.ctx_of("rrk")) if xd[a] >= pd.Timestamp("2020-08-03")][:3]
    for k in KINDS:
        p = out / OUTS[k]
        if not p.exists():
            bad.append("нет %s" % p.name)
            continue
        df, t0 = pd.read_parquet(p), time.time()
        bad += ["%s: %s ≠ rck.parquet" % (k, c) for c in same_as_rck(df)]
        parts = _quiet(RW.walk, k, set(first))
        ok = len(parts) == len(first) and all(_check_month(k, df, a, b, r) for a, b, r in parts)
        print("%s: d, t_plus, rv = rck побитно: %s; 3 первых активных месяца пересчитаны побитно: %s (%.0f с)" % (k, not same_as_rck(df), ok, time.time() - t0))
        bad += ["%s: пересчёт месяцев ≠ parquet" % k] * (not ok)
    return bad + ["--check изменил файлы"] * (_hashes(out) != h0)


def check_archive() -> list:
    """I.G2: sha256 R/rck, RD/*, AC/* равны записанным в ключе; прежняя часть реестра цела (`rr_reg.check`). Чужие ключи CHECKPOINT базовой копии в ключе не записаны — не проверяются."""
    return RG.check()


def main(argv) -> int:
    if "--run" in argv:
        sel = argv[argv.index("--run") + 1]
        t0 = time.time()
        run_all(KINDS if sel == "all" else (sel,))
        print("записано, %.0f с" % (time.time() - t0))
        return 0
    for flag, f in (("--check", check), ("--check-archive", check_archive)):
        if flag in argv:
            bad = f()
            print("%s: %s" % (flag, "ok" if not bad else "FAIL " + "; ".join(bad)))
            return 1 if bad else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
