"""CLI листа В14-H5R5. Из корня копии:

python3 -W ignore -m models_v2.gl3v.lgbm_h5b --data-root R MODE [--budget МИН]
MODE: --fit ID (B0, H5-18, H5-18.S, H5-18.C, H5-19, H5-19.S, H5-19.C) | --known | --status | --judge | --check | --t19 H5-18|H5-19 | --check-t19 | --check-order | --check-guard | --check-reads

--fit — обучение недостающих шагов в пределах бюджета (по умолчанию 8 минут; rc 3 — не всё готово, повторить); --known — известный ответ GF175 (разд. 2 PORYADOK); --judge — таблицы и вердикты;
--check — пересборка и сверка с записанным (ничего не пишет); --t19 — тест 2019 замороженного протокола, только у принятой ступени. `--gate`, `--full` и неизвестное — отказ (rc 2) без чтения и записи.
"""
from __future__ import annotations

import sys
from pathlib import Path

from models_v2.gl3v.lgbm_h5b import spec

MODES = ("--known", "--status", "--judge", "--check", "--check-t19", "--check-order", "--check-guard", "--check-reads", "--check-judge")
USAGE = "использование: --data-root R (--fit ID | --known | --status | --judge | --check | --t19 H5-18|H5-19 | --check-t19 | --check-judge | --check-order | --check-guard | --check-reads) [--budget МИН]"


def parse(a: list) -> tuple:
    """(режим, аргумент режима, data-root, бюджет секунд) или (None, сообщение, None, None)."""
    if "--gate" in a or "--full" in a:
        return None, "отказ: режимы --gate и --full в этом листе не запускаются (только dev)", None, None
    mode, arg, root, budget, i = [], None, None, 8 * 60.0, 0
    while i < len(a):
        if a[i] in MODES:
            mode.append(a[i])
        elif a[i] == "--fit" and i + 1 < len(a) and a[i + 1] in spec.CONFIGS:
            mode.append("--fit")
            arg, i = a[i + 1], i + 1
        elif a[i] == "--t19" and i + 1 < len(a) and a[i + 1] in spec.STAGES:
            mode.append("--t19")
            arg, i = a[i + 1], i + 1
        elif a[i] == "--data-root" and i + 1 < len(a):
            root, i = a[i + 1], i + 1
        elif a[i] == "--budget" and i + 1 < len(a) and a[i + 1].replace(".", "", 1).isdigit():
            budget, i = 60.0 * float(a[i + 1]), i + 1
        else:
            return None, f"отказ: неизвестный аргумент {a[i]!r}", None, None
        i += 1
    if len(mode) != 1 or root is None:
        return None, USAGE, None, None
    return mode[0], arg, root, budget


def main(a: list) -> int:
    mode, arg, root, budget = parse(a)
    if mode is None:
        print(arg)
        return 2
    paths = spec.Paths(root=Path(root))
    from models_v2.gl3v.lgbm_h5b import train
    if mode == "--fit":
        done, total, sec = train.run_config(arg, paths, budget)
        print(f"{arg}: шагов {done}/{total}, {sec:.0f} с" + ("" if done == total else "; повторить команду"))
        return 0 if done == total else 3
    if mode == "--status":
        rows, total, stale = train.status(paths)
        for r in rows:
            print(r)
        print(f"всего {total} из {spec.N_MODELS}, устаревших {stale}")
        return 0 if total == spec.N_MODELS and stale == 0 else 1
    from models_v2.gl3v.lgbm_h5b import checks
    return checks.run(mode, arg, paths)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
