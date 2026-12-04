"""H22B CLI: `python3 -W ignore -m models_v2.gl3v.lgbm_h22b.run <режим>`.

--inputs  срезы dev из внешнего корня (только чтение);   --stop  3 обучения (зерно 42, 2017–2019) и решение → STOP.csv;
--rest    остальные 12 + контроль 5 (только при GO);     --report  таблицы и H22B_DEV.md (только после --rest);
--check   сверка таблиц с рядами, ничего не пишет и не обучает. Неизвестный флаг — отказ (argparse, rc 2) до любых действий.
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from models_v2.gl3v.lgbm_h22b import evalh, inputs, report, store, train

STOP_CSV = store.RES / "STOP.csv"
MODES = ("inputs", "stop", "rest", "report", "check")


def context():
    _, pr, X, ok = train.build()
    return (pr, X, ok), pr


def do_stop() -> None:
    if STOP_CSV.exists():
        raise SystemExit("отказ: STOP.csv уже записан (правило остановки применяется один раз)")
    ctx, pr = context()
    Z = pd.concat([store.ensure(ctx, "Z", 42, Y) for Y in evalh.STOP_YEARS], ignore_index=True)
    s = evalh.stop_rule(evalh.frame(pr), Z)
    s["utc"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
    store.RES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([s]).to_csv(STOP_CSV, index=False)
    print(s)


def do_rest() -> None:
    st = pd.read_csv(STOP_CSV)
    if st["decision"].iloc[0] != "GO":
        raise SystemExit("отказ: правило остановки = STOP, остальные обучения не запускаются")
    ctx, _ = context()
    for seed in train.SEEDS:
        for Y in train.DEV_YEARS:
            store.ensure(ctx, "Z", seed, Y)
    for Y in train.DEV_YEARS:
        store.ensure(ctx, "ZP", 42, Y)


def do_check() -> None:
    ctx, pr = context()
    D = evalh.frame(pr)
    problems = report.check(D)
    if problems:
        raise SystemExit("CHECK FAIL: " + "; ".join(problems))
    print("CHECK OK")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for m in MODES:
        ap.add_argument(f"--{m}", action="store_true")
    a = ap.parse_args(argv)
    chosen = [m for m in MODES if getattr(a, m)]
    if len(chosen) != 1:
        raise SystemExit("нужен ровно один режим: " + ", ".join(f"--{m}" for m in MODES))
    m = chosen[0]
    if m == "inputs":
        print(inputs.make())
    elif m == "stop":
        do_stop()
    elif m == "rest":
        do_rest()
    elif m == "report":
        ctx, pr = context()
        report.write(evalh.frame(pr))
    else:
        do_check()


if __name__ == "__main__":
    main()
