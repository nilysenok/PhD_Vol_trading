"""CLI листа В16-RVI5. Из корня копии:

python3 -W ignore -m models_v2.gl3v.lgbm_h5v --data-root R MODE [--budget МИН]
MODE: --fit ID (B0, B0X, H5-25, H5-25.S, H5-25X, H5-26, H5-26.S, H5-26X) | --status | --sums | --sdvig | --nan | --known | --check-defect | --check-judge | --judge | --check | --t19 | --check-t19 | --tail | --check-order | --check-guard | --check-reads

--fit — обучение недостающих шагов в пределах бюджета (по умолчанию 8 минут; rc 3 — не всё готово, повторить); --sums — sha внешних файлов против SHA256SUMS.txt; --sdvig — Д1, пишет SDVIG.csv;
--known — известный ответ GF175; --judge — таблицы и вердикты; --check — пересборка и сверка с записанным; --t19 — тест 2019 замороженного протокола у принятых; --tail — описательно у принятых.
`--gate`, `--full` и неизвестное — отказ (rc 2) без чтения и записи.
"""
from __future__ import annotations

import sys
from pathlib import Path

from models_v2.gl3v.lgbm_h5v import spec

MODES = ("--status", "--sums", "--sdvig", "--nan", "--known", "--check-defect", "--check-judge", "--judge", "--check", "--t19", "--check-t19", "--tail", "--check-order", "--check-guard", "--check-reads")
USAGE = "использование: --data-root R (--fit ID | " + " | ".join(MODES) + ") [--budget МИН]"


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
    paths = spec.mk_paths(Path(root))
    if mode == "--fit":
        from models_v2.gl3v.lgbm_h5v import fit
        done, total, sec = fit.run_config(arg, paths, budget)
        print(f"{arg}: шагов {done}/{total}, {sec:.0f} с" + ("" if done == total else "; повторить команду"))
        return 0 if done == total else 3
    from models_v2.gl3v.lgbm_h5v import checks
    return checks.run(mode, arg, paths)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
