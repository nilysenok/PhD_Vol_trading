"""T2S5: CLI XGBoost h1, h5, h22 — упрощение (`S5_CARD.md`). Неизвестная команда — отказ (rc 2) до любой записи; проверки (`--check-*`) ничего не пишут.

status H | control H | register H ID | compute H ID | decide H ID | record H ID | full H ID | fullcalc H ID | recordfull H ID | --check-card | --check-order
Счёт: `python3 -W ignore -m models_v2.gl3v.t2s5.run compute 5 F7` (XGBoost `n_jobs = 2`). Регистрация — до счёта, решение — до регистрации следующей ступени лестницы.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.t2s5 import calc, cli, spec as S
from models_v2.gl3v.t2s5.case import Case

USAGE = __doc__
ALL_YEARS = tuple(range(2017, 2026))


def control(C: Case) -> int:
    """Вложение: база собственным движком (n_jobs = 2) = записанный ряд базы побитно (F, trees) по трём зёрнам и всем годам; сведения о моделях — в `T2S5.B_control_h{h}.json`."""
    out = C.control_path()
    calc.refuse_overwrite([out])
    out.parent.mkdir(parents=True, exist_ok=True)
    cx, info = calc.make_ctx(C.h), []
    for i, seed in enumerate(C.seeds):
        df, inf = calc.series(cx, C.base_cfg, seed, ALL_YEARS)
        fs = [C.base_dev[i]] + ([C.base_add[i]] if C.base_add else [])
        ref = pd.concat([pd.read_parquet(p) for p in fs], ignore_index=True).sort_values(["date", "ticker"], ignore_index=True)
        got = df.sort_values(["date", "ticker"], ignore_index=True)
        if not (len(ref) == len(got) and np.array_equal(got["F"].to_numpy(), ref["F"].to_numpy()) and np.array_equal(got["trees"].to_numpy(), ref["trees"].to_numpy())):
            raise SystemExit(f"h{C.h} база зерно {seed}: движок t2s5 не совпал с записанным рядом побитно — ничего не записано")
        info += inf
    out.write_text(json.dumps({"id": C.base_label, "cfg": C.base_cfg.__dict__, "models": info}, indent=1, sort_keys=True, default=str))
    print(f"h{C.h} {C.base_label}: побитно совпал по F и trees, {len(C.seeds)} зерна × {len(ALL_YEARS)} лет")
    return 0


def main(a: list) -> int:
    flags = {"--check-card": cli.check_card, "--check-order": cli.check_order}
    if len(a) == 1 and a[0] in flags:
        return max(flags[a[0]](S.CASES[h]) for h in S.HS)
    if len(a) >= 2 and a[1].isdigit() and int(a[1]) in S.HS:
        return cli.run_case(S.CASES[int(a[1])], [a[0]] + a[2:], calc, control)
    print(USAGE)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
