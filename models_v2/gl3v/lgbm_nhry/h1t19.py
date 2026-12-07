"""Повтор прогона теста 2019 h1 (виды `PO` и `P`) ради ряда: тот же путь, что `lgbm_nh1.gate._t19`, но без замка ворот и записи в каталоги ворот.

Это повтор уже открытых чисел (0,267570 и 0,266391), не новое открытие. Условие приёма: М17 теста и валидации 2018 равны записанным полным знакам (`VOROTA_REZULTAT.csv`) до 1e-9,
иначе RuntimeError («стоп и разбор»); ряд при этом всё равно записывается под именем `*.REJECT.parquet`, а не принятым. Журнал открытий `OPENINGS.jsonl` не пишется.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h1f import pipe
from models_v2.gl3v.lgbm_nh1 import design, spec as s1, steps, support
from models_v2.gl3v.lgbm_nht import guard as tguard
from models_v2.gl3v.lgbm_nhry import spec
from models_v2.gl3v.lgbm_t19 import cut, score as t19score
from models_v2.gl3v.t3 import c2final, eng

TOL = 1e-9


def recorded(vid: str) -> tuple:
    """(М17 теста, М17 валидации 2018) полными знаками из записи ворот."""
    r = pd.read_csv(spec.H1T19_CSV[vid]).iloc[0]
    return float(r["m17_test"]), float(r["m17_val2018"])


def compute(vid: str, env, threads: int = 3) -> dict:
    """Весь путь `_t19`: вход, опора с PIT, обучение по ≤ 31.12.2017, шаги 2018 и 2019; возвращает геометрические ряды и числа."""
    inp, X2 = env.inputs(s1.BASE)
    pr = inp[0]
    al = env.support(pr)
    support.check_pit(al)
    inp_v, X = design.apply(vid, inp, X2, al)
    sp = env.spec()
    fit = eng.make_split(pr, cut.Y_TEST, sp)[0]
    tguard.check_train(pr, fit[inp_v[4][fit]])
    mine = steps.run(inp_v, X, sp, s1.YEARS_T19, threads, False)
    tp = mine["tr_raw"][42][["date", "ticker", "tp"]].drop_duplicates(["date", "ticker"])
    keys = sorted(mine["ens"])
    ens = [mine["ens"][s].drop(columns=["tp"], errors="ignore").merge(tp, on=["date", "ticker"], how="left", validate="one_to_one") for s in keys]
    yr = lambda f: pd.to_datetime(f["date"]).dt.year  # noqa: E731
    test = [f[yr(f) == cut.Y_TEST].reset_index(drop=True) for f in ens]
    val = [f[(yr(f) == 2018) & (pd.to_datetime(f["tp"]) <= tguard.VAL_LAST)].reset_index(drop=True) for f in ens]
    m_test, _, n, _ = t19score.m17(t19score.loss_rows(test, "geo"))
    m_val = t19score.m17(t19score.loss_rows(val, "geo"))[0]
    geo = c2final.geo([f[yr(f).isin((2018, 2019))].reset_index(drop=True) for f in ens])
    geo = geo.merge(tp, on=["date", "ticker"], how="left", validate="one_to_one")
    seeds = pd.concat([f[yr(f).isin((2018, 2019))].assign(seed=s) for s, f in zip(keys, ens)], ignore_index=True)
    return {"geo": geo, "seeds": seeds, "m17_test": m_test, "m17_val2018": m_val, "n_test": n}


def accept(vid: str, res: dict) -> dict:
    """Сверка с записанными числами: |Δ| ≤ 1e-9 по тесту и валидации, строк теста 4284; иначе RuntimeError."""
    rt, rv = recorded(vid)
    d = {"test": res["m17_test"] - rt, "val2018": res["m17_val2018"] - rv}
    if abs(d["test"]) > TOL or abs(d["val2018"]) > TOL or res["n_test"] != cut.N_TEST:
        raise RuntimeError(f"повтор h1 {vid}: Δ теста {d['test']:.3e}, Δ валидации {d['val2018']:.3e}, строк {res['n_test']}: СТОП, разбор")
    return d


def run(vid: str, env, threads: int = 3, out: Path = spec.OUT) -> dict:
    t0 = time.time()
    if vid not in spec.H1T19:
        raise SystemExit(f"ОТКАЗ: вид {vid!r}; допустимы {tuple(spec.H1T19)}")
    res = compute(vid, env, threads)
    out.mkdir(parents=True, exist_ok=True)
    spec.check_limit(res["geo"])
    ok = True
    try:
        d = accept(vid, res)
    except RuntimeError as e:
        ok, d = False, str(e)
    path = spec.h1t19_path(vid) if ok else out / f"H1T19_{vid}.REJECT.parquet"
    res["geo"].to_parquet(path, index=False)
    res["seeds"].to_parquet(out / f"H1T19_{vid}.seeds.parquet", index=False)
    meta = {"vid": vid, "accepted": ok, "m17_test": res["m17_test"], "m17_val2018": res["m17_val2018"], "recorded": recorded(vid), "delta": d,
            "n_test": res["n_test"], "rows": len(res["geo"]), "sec": round(time.time() - t0, 1), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / f"H1T19_{vid}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    if not ok:
        raise RuntimeError(d)
    return meta
