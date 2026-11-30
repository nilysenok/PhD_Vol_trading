"""K3-0: MON full — LightGBM h22 с монотонностью (cfg M22 цикла C11), три зерна 42–44, шаги 2017–2026 (как `T3c3.NOES.full`); ln f_MON = среднее ln f_s по зёрнам.

Код и спецификация — `t3c11.fit.forecast(cfg M22, seed, "full")` без изменений (не правится); PIT, эмбарго по h (№ 228) и блок ES (№ 99) — утверждения самого `fit_step`.
Вложение (M1): строки dev-части прогноза побитно равны `T3c11.M22.h22.s<seed>` (ключ date, ticker); иначе отказ ДО записи. Регистрация — до расчёта (M8); готовый ряд не перезаписывается (M13).
python3 -W ignore -m models_v2.gl3v.t4k3.mon_full --run <42|43|44>     (запуск по одному зерну; неизвестная команда — rc 2 без записи)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.t4k3 import reg as R


def check_dev_part(fc: pd.DataFrame, ref: pd.DataFrame) -> int:
    """Побитное вложение: каждая строка dev-ряда `ref` есть в `fc`, f совпал по битам, rv совпал. Возвращает число сверенных строк; иначе отказ."""
    m = ref.merge(fc, on=["date", "ticker"], how="left", suffixes=("", "_full"), validate="one_to_one")
    if m["f_full"].isna().any():
        raise R.Refusal(f"вложение: {int(m['f_full'].isna().sum())} строк dev-ряда нет в full-прогнозе")
    if not (np.array_equal(m["f"].to_numpy(), m["f_full"].to_numpy()) and np.array_equal(m["rv"].to_numpy(), m["rv_full"].to_numpy())):
        raise R.Refusal(f"вложение: dev-часть ≠ T3c11.M22 побитно, max|Δ f| = {float(np.abs(m['f'] - m['f_full']).max())}")
    return len(m)


def geo_mean(series: list) -> pd.Series:
    """ln f_MON = среднее ln f_s по зёрнам; ряды индексированы (date, ticker) и обязаны совпасть по ключу (M2: не одно зерно)."""
    if len(series) != len(R.SEEDS):
        raise R.Refusal(f"зёрен {len(series)} из {len(R.SEEDS)}")
    idx = series[0].index
    if any(not s.index.equals(idx) for s in series[1:]):
        raise R.Refusal("ключи зёрен не совпали")
    return pd.concat([np.log(s) for s in series], axis=1).mean(axis=1)


def mon_ln(out: Path = R.T4) -> pd.Series:
    """ln MON из трёх файлов зёрен (с охраной дат), индекс (date, ticker)."""
    ss = []
    for s in R.SEEDS:
        d = R.read_guarded(R.mon_file(s, out))
        ss.append(d.set_index(["date", "ticker"])["f"])
    return geo_mean(ss)


def run(seed: int, reg: R.Reg | None = None, out: Path = R.T4, t3: Path = R.T3, forecast=None) -> Path:
    """Один шаг счёта: зерно seed. Порядок: регистрация → отказ перезаписи → прогноз → охрана дат → вложение → запись (parquet атомарно, затем json)."""
    reg = reg or R.Reg()
    if seed not in R.SEEDS:
        raise R.Refusal(f"зерно {seed} не из {R.SEEDS}")
    rec = reg.registered(R.MON)
    pq, js = R.mon_file(seed, out), R.mon_meta(seed, out)
    exist = [str(p) for p in (pq, js) if p.exists()]
    if exist:
        raise R.Refusal(f"ряд уже записан, перезапись отказана: {exist}")
    from models_v2.gl3v.t3 import keys
    from models_v2.gl3v.t3c11 import fit, spec as S
    cfg = S.cfg_of("M22")
    fc, _, steps, cols = (forecast or fit.forecast)(cfg, seed, "full")
    R.guard_frame(fc, "MON full")
    n = check_dev_part(fc, R.read_guarded(t3 / f"T3c11.M22.h22.s{seed}.parquet"))
    tmp = pq.with_suffix(".tmp")
    fc.to_parquet(tmp)
    os.replace(tmp, pq)
    meta = {"id": R.MON, "h": 22, "seed": seed, "scope": "full", "stage_cfg": cfg.__dict__, "spec": fit.spec_of(22, "full"), "n_rows": len(fc), "dev_rows_bitwise": n,
            "n_features": len(cols), "code_sha": rec["code_sha"], "data_sha": keys.data_sha(), "registered": rec["time"], "steps": steps,
            "max_date": str(fc["date"].max().date())}
    js.write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    return pq


def main(a: list) -> int:
    if len(a) == 2 and a[0] == "--run" and a[1].isdigit():
        p = run(int(a[1]))
        print("записано:", p.name)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
