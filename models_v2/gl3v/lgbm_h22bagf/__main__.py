"""CLI: python3 -W ignore -m models_v2.gl3v.lgbm_h22bagf --sha | --dev-equal|--gate --cand K --data-root P [--workers N] | --check --cand K.
K = H22-60.BAG | H22-60.BAGK1. Неизвестный флаг или кандидат — отказ (rc 2) без чтения и записи.

`--gate` на реальных данных запускает только дирижёр после строки версии в docs/plany/lgbm/VOROTA.csv (формат: candidate,status,code_sha256,date,note; status = «разрешено»; sha — из `--sha`).
Порядок ворот: сначала H22-60.BAG (обучает 480 моделей шагов 2021–2025, возобновляемо), затем H22-60.BAGK1 (члены из файла, обучений нет). `--dev-equal` читает только dev и пишет отметку с sha кода.
`--workers` — число процессов обучения (по умолчанию 6; LightGBM `n_jobs` = 1 у каждой модели).
"""
from __future__ import annotations

import sys

from models_v2.gl3v.lgbm_h22bagf import window as W

MODES = ("--sha", "--dev-equal", "--gate", "--check")
USAGE = "использование: --sha | --dev-equal|--gate --cand H22-60.BAG|H22-60.BAGK1 --data-root P [--workers N] | --check --cand K"


def parse(a: list) -> tuple:
    """(режим, data-root, кандидат, workers) или (None, сообщение, None, 0)."""
    mode, root, cand, workers, i = [], None, None, 6, 0
    while i < len(a):
        if a[i] in MODES:
            mode.append(a[i])
        elif a[i] in ("--data-root", "--cand", "--workers") and i + 1 < len(a):
            if a[i] == "--data-root":
                root = a[i + 1]
            elif a[i] == "--cand":
                cand = a[i + 1]
            elif a[i + 1].isdigit() and int(a[i + 1]) > 0:
                workers = int(a[i + 1])
            else:
                return None, f"отказ: --workers {a[i + 1]!r}", None, 0
            i += 1
        else:
            return None, f"отказ: неизвестный аргумент {a[i]!r}", None, 0
        i += 1
    if cand is not None and cand not in W.CANDS:
        return None, f"отказ: неизвестный кандидат {cand!r}; допустимы {sorted(W.CANDS)}", None, 0
    if len(mode) != 1 or (mode[0] != "--sha" and cand is None) or (mode[0] in ("--dev-equal", "--gate") and not root):
        return None, USAGE, None, 0
    return mode[0], root, cand, workers


def main(a: list, paths: W.Paths | None = None, matrix_fn=None) -> int:
    mode, root, cand, workers = parse(a)
    if mode is None:
        print(root)
        return 2
    if mode == "--sha":
        from models_v2.gl3v.lgbm_h22bagf import closure
        print(closure.code_sha())
        return 0
    paths = paths or W.Paths(W.CANDS[cand])
    if paths.cand.name != cand:
        print(f"отказ: пути заданы для {paths.cand.name}, а не {cand}")
        return 2
    if mode == "--check":
        from models_v2.gl3v.lgbm_h22bagf import check
        return check.main(paths)
    if mode == "--dev-equal":
        from models_v2.gl3v.lgbm_h22bagf import devequal
        return devequal.main(root, paths, matrix_fn)
    from models_v2.gl3v.lgbm_h22bagf import gate
    return gate.main(root, paths, workers, matrix_fn)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
