"""T3S4: CLI LightGBM h5 — упрощение (`S4_CARD.md`). Неизвестная команда — отказ (rc 2) до любой записи; проверки (`--check-*`) ничего не пишут.

status | control | register ID | compute ID | decide ID | record ID | full ID | fullcalc ID | recordfull ID | --check-card | --check-order
Счёт: `python3 -W ignore -m models_v2.gl3v.t3s4.run compute F20` (LightGBM `n_jobs = 2`). Регистрация — до счёта, решение — до регистрации следующей ступени лестницы.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from models_v2.gl3v.t2s5 import cli
from models_v2.gl3v.t2s5.case import Case
from models_v2.gl3v.t3s4 import fit, spec as S

USAGE = __doc__
ALL_YEARS, DEV_YEARS = tuple(range(2017, 2026)), tuple(range(2017, 2022))


def _same(got: pd.DataFrame, paths: list, what: str) -> None:
    ref = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True).sort_values(["date", "ticker"], ignore_index=True)
    got = got.sort_values(["date", "ticker"], ignore_index=True)
    if not (len(ref) == len(got) and np.array_equal(got["f"].to_numpy(), ref["f"].to_numpy())):
        raise SystemExit(f"{what}: движок t3s4 не совпал с записанным рядом побитно — ничего не записано")


def control(C: Case) -> int:
    """Вложение: база `T3S2.R2` (3 зерна, 2017–2025) и ряд ABL (зерно 42, dev) собственным движком (n_jobs = 2) = записанные ряды побитно; сведения о моделях базы — в `T3S4.B_control_h5.json`."""
    out = C.control_path()
    fit.refuse_overwrite([out])
    out.parent.mkdir(parents=True, exist_ok=True)
    info = []
    for i, seed in enumerate(C.seeds):
        fc, st, _ = fit.forecast(C.base_cfg, seed, ALL_YEARS)
        _same(fc, [C.base_dev[i], C.base_add[i]], f"база зерно {seed}")
        info += [{**m, "seed": seed} for m in st]
    fc, _, _ = fit.forecast(replace(C.base_cfg, n=250, train="fit", seeds=(42,)), 42, DEV_YEARS)
    _same(fc, [C.reuse["GF250"][0]], "ABL зерно 42")
    out.write_text(json.dumps({"id": C.base_label, "cfg": C.base_cfg.__dict__, "models": info}, indent=1, sort_keys=True, default=str))
    print(f"{C.base_label}: побитно совпал по f, 3 зерна × {len(ALL_YEARS)} лет; ABL (зерно 42, dev) побитно")
    return 0


def main(a: list) -> int:
    flags = {"--check-card": cli.check_card, "--check-order": cli.check_order}
    if len(a) == 1 and a[0] in flags:
        return flags[a[0]](S.C)
    if a:
        return cli.run_case(S.C, a, fit, control)
    print(USAGE)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
