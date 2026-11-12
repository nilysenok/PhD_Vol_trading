"""S-B10-IMPL-3 (Ж-260; `S_B10_SPEC.md`, разд. 10.4): запуск проходов Б10 и запись выходов. Новый файл (спецификация 10.1 допускает `b10_*.py`); `b10_walk` не менялся.
Каждый запуск начинается с сторожа «реестр до прогноза»: все пять строк в реестре и `b10_reg.check()` пуст — иначе отказ до любого parquet.
Команды (`python3 -W ignore -m models_v2.s18.b10_run ...`):
- `--run VAR [VAR ...] [--log ФАЙЛ]`: проход вида (месяцы возобновляются из `B10/_part/<вид>_<ключ кода>/`) → `B10/<вид>.parquet`, перезапуски → `_part/restarts_<вид>.parquet`; время — в лог и на экран;
- `--rerun [--log ФАЙЛ]`: повтор b10 со стартами 5…9 в памяти (без `_part/` вида) → `_part/restarts_rerun.parquet`;
- `--finish`: `_part/restarts_*.parquet` → `B10/restarts.parquet` (колонка `set`: main / rerun), печать разброса L по перезапускам (не гейт);
- `--check`: гейт R.G2 (`b10_run_chk`), только чтение.
Статус по ходу счёта: `python3 -W ignore -m models_v2.s18.b10_walk --status`."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)

import sys
import time

import numpy as np
import pandas as pd

from models_v2.s18 import b10_model as BM
from models_v2.s18 import b10_reg as REG
from models_v2.s18 import b10_walk as BW
from models_v2.s18 import b10_walk_m as BWM

RE_SEEDS = tuple(range(5, 10))


class Tee:
    def __init__(self, path):
        self.f, self.o = (open(path, "a", encoding="utf-8") if path else None), sys.stdout

    def write(self, s):
        self.o.write(s)
        if self.f:
            self.f.write(s)
            self.f.flush()

    def flush(self):
        self.o.flush()


def guard() -> None:
    for i in REG.IDS:
        REG.require(i)
    bad = REG.check()
    if bad:
        raise SystemExit("реестр до прогноза: " + "; ".join(bad))


def work_dir(var: str):
    return BW.B10_DIR / "_part" / ("%s_%s" % (var, BW.code_key()))


def run_var(var: str) -> pd.DataFrame:
    t0 = time.time()
    parts = BW.walk(var, work=work_dir(var))
    df, rs = BW.assemble(var, parts), BW.restarts_of(var, parts)
    BW.B10_DIR.mkdir(parents=True, exist_ok=True)
    (BW.B10_DIR / "_part").mkdir(exist_ok=True)
    rs.to_parquet(BW.B10_DIR / "_part" / ("restarts_%s.parquet" % var), index=False)
    df.to_parquet(BW.B10_DIR / (var + ".parquet"), index=False)
    print("G-time %s: %.1f с (месяцев %d, активных %d); запись %s.parquet" % (var, time.time() - t0, len(parts), int(df["active"].groupby(df["refit_B"]).first().sum()), var), flush=True)
    return df


def fit_set_rerun(V, kind: str, lam: float, mode: str) -> tuple:
    om, c, m = BM.stats(V, kind, mode)
    v, sp, runs = BM.fit_full(V, kind, lam, c, m, mode, om, seeds=RE_SEEDS)
    return v, sp, runs, om, c, m


def run_rerun() -> None:
    t0, orig = time.time(), BWM.fit_set
    BWM.fit_set = fit_set_rerun     # только в памяти этого процесса; восстанавливается ниже (класс № 43 / 110)
    try:
        parts = BW.walk("b10")
        rs, re = BW.restarts_of("b10", parts), BW.assemble("b10", parts)
    finally:
        BWM.fit_set = orig
    main = pd.read_parquet(BW.B10_DIR / "b10.parquet", columns=["d", "F"])
    dl = np.log(re["F"].to_numpy(float)) - np.log(main["F"].to_numpy(float))
    (BW.B10_DIR / "_part").mkdir(parents=True, exist_ok=True)
    rs.to_parquet(BW.B10_DIR / "_part" / "restarts_rerun.parquet", index=False)
    pd.DataFrame(dict(d=main["d"], dlnF=dl)).to_parquet(BW.B10_DIR / "_part" / "rerun_dlnF.parquet", index=False)     # разность ln F для COMP 3(а); сам ряд повтора не пишется
    print("G-time rerun b10 (старты 5…9): %.1f с; строк перезапусков %d; max |Δ ln F| %.3g; доля дат |Δ ln F| > 0,01: %.4f" % (time.time() - t0, len(rs), np.abs(dl).max(), np.mean(np.abs(dl) > 0.01)), flush=True)


def finish() -> None:
    d, out = BW.B10_DIR / "_part", []
    for var in list(BW.VARS) + ["rerun"]:
        r = pd.read_parquet(d / ("restarts_%s.parquet" % var))
        out.append(r.assign(set="rerun" if var == "rerun" else "main"))
    rs = pd.concat(out, ignore_index=True)
    rs.to_parquet(BW.B10_DIR / "restarts.parquet", index=False)
    for var in ("b10", "b10p", "b10f", "b10s"):
        for st in ("main",) + (("rerun",) if var == "b10" else ()):
            g = rs[(rs["var"] == var) & (rs["set"] == st) & (rs["r"] >= 0)].groupby("refit_B")
            sp = g["L"].agg(lambda s: s.max() - s.min())
            div = sum(float(np.ptp(t[list(BM.NAMES_B)].to_numpy(float)[t["L"].to_numpy(float) <= t["L"].min() + 1e-8], axis=0).max()) > 0.5 for _, t in g)
            print("%s (%s): месяцев %d; разброс L по перезапускам: медиана %.3g, max %.3g; месяцев, где почти-минимумы L (в пределах 1e-8) расходятся по b > 0,5: %d" % (var, st, len(sp), sp.median(), sp.max(), div))


if __name__ == "__main__":
    a = sys.argv[1:]
    log = a[a.index("--log") + 1] if "--log" in a else None
    if "--check" in a:
        from models_v2.s18 import b10_run_chk as K
        bad = K.check()
        print("b10_run --check: %s" % ("ok" if not bad else "FAIL " + "; ".join(bad)))
        sys.exit(1 if bad else 0)
    sys.stdout = Tee(log)
    if "--finish" in a:
        finish()
    elif "--rerun" in a:
        guard()
        run_rerun()
    elif "--run" in a:
        guard()
        for v in [x for x in a[a.index("--run") + 1:] if x in BW.VARS]:
            run_var(v)
    else:
        raise SystemExit("укажите --run VAR…, --rerun, --finish или --check")
