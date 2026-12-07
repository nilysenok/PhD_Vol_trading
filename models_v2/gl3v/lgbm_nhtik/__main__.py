"""CLI листа В26-TIK. Из корня копии:

python3 -W ignore -m models_v2.gl3v.lgbm_nhtik --data-root R MODE [--h 22|5|1] [--seed S] [--budget МИН]
MODE: --fit | --known | --align | --status | --table | --s0-itog | --s0-fit | --s0-status
--full и --gate здесь отказ (rc 2); одноразовая команда ворот чистой S0 — отдельный пакетный модуль `s0full` (`python3 -m models_v2.gl3v.lgbm_nhtik.s0full --full`).
Только dev (≤ 31.12.2021). Обучение — не больше 3 потоков на процесс (`lgbm_h5c` NJOBS / `n_jobs` шага).
"""
from __future__ import annotations

import sys

MODES = ("--fit", "--known", "--align", "--status", "--table", "--s0-itog", "--s0-fit", "--s0-status", "--s0-score")


def parse(a: list) -> tuple:
    """(режим, {h, seed, budget, root}) или (None, сообщение)."""
    if "--full" in a or "--gate" in a:
        return None, "отказ: --full и --gate в этом режиме не запускаются (только dev); см. s0full"
    mode, o, i = [], {"h": None, "seed": None, "budget": 8.0, "root": None}, 0
    while i < len(a):
        x, nx = a[i], (a[i + 1] if i + 1 < len(a) else None)
        if x in MODES:
            mode.append(x)
        elif x == "--h" and nx in ("1", "5", "22"):
            o["h"], i = int(nx), i + 1
        elif x == "--seed" and nx in ("42", "43", "44"):
            o["seed"], i = int(nx), i + 1
        elif x == "--budget" and nx and nx.replace(".", "", 1).isdigit():
            o["budget"], i = float(nx), i + 1
        elif x == "--data-root" and nx:
            o["root"], i = nx, i + 1
        else:
            return None, f"отказ: неизвестный аргумент {x!r}"
        i += 1
    if len(mode) != 1 or o["root"] is None or (mode[0] == "--fit" and o["h"] is None):
        return None, "использование: --data-root R (--fit --h H [--seed S] | --known | --align | --status | --table | --s0-itog | --s0-fit --h 22|1 | --s0-status) [--budget МИН]"
    return mode[0], o


def main(a: list) -> int:
    mode, o = parse(a)
    if mode is None:
        print(o)
        return 2
    from models_v2.gl3v.lgbm_nhtik import cmd
    return cmd.dispatch(mode, o)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
