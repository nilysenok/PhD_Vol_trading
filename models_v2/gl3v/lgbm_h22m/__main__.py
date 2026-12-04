"""CLI: python3 -m models_v2.gl3v.lgbm_h22m --sha | --build-calendar --data-root P | --dev --data-root P | --cand K --nest|--dev-equal|--gate --data-root P | --cand K --check.
K = H22-11.ENS.K | H22-18.ENSK1.K. Неизвестный флаг или кандидат — отказ (rc 2) без записи и чтения.

`--gate` на реальных данных запускает только дирижёр после строки кандидата в docs/plany/lgbm/VOROTA.csv (формат — `lgbm_h22f/vorota.py`). `--sha` печатает sha замыкания кода (общий для обоих кандидатов).
`--build-calendar` пишет `data/regen/gl3v_lgbm/kalendar/kalendar_pit.csv`; после него sha файла записывается в `window.CAL_PIT_SHA` (код проверяет его до чтения строк).
"""
from __future__ import annotations

import sys

from models_v2.gl3v.lgbm_h22m import window as W

MODES = ("--sha", "--build-calendar", "--dev", "--nest", "--dev-equal", "--gate", "--check")
NEED_ROOT = ("--build-calendar", "--dev", "--nest", "--dev-equal", "--gate")
NO_CAND = ("--sha", "--build-calendar", "--dev")


def parse(a: list) -> tuple:
    """(режим, data-root, кандидат) или (None, сообщение, None)."""
    mode, root, cand, i = [], None, None, 0
    while i < len(a):
        if a[i] in MODES:
            mode.append(a[i])
        elif a[i] in ("--data-root", "--cand") and i + 1 < len(a):
            if a[i] == "--data-root":
                root = a[i + 1]
            else:
                cand = a[i + 1]
            i += 1
        else:
            return None, f"отказ: неизвестный аргумент {a[i]!r}", None
        i += 1
    if cand is not None and cand not in W.CANDS:
        return None, f"отказ: неизвестный кандидат {cand!r}; допустимы {sorted(W.CANDS)}", None
    if len(mode) != 1 or (mode[0] not in NO_CAND and cand is None) or (mode[0] in NEED_ROOT and not root):
        return None, "использование: --sha | --build-calendar|--dev --data-root P | --cand K --nest|--dev-equal|--gate --data-root P | --cand K --check", None
    return mode[0], root, cand


def main(a: list, paths: W.Paths | None = None, cal_out=None) -> int:
    mode, root, cand = parse(a)
    if mode is None:
        print(root)
        return 2
    if mode == "--sha":
        from models_v2.gl3v.lgbm_h22m import closure
        print(closure.code_sha())
        return 0
    if mode == "--build-calendar":
        from models_v2.gl3v.lgbm_h22m import calbuild
        return calbuild.main(root, cal_out)
    if mode == "--dev":
        from models_v2.gl3v.lgbm_h22m import dev
        return dev.main(root, {n: W.Paths(c) for n, c in W.CANDS.items()} if paths is None else {paths.cand.name: paths})
    paths = paths or W.Paths(W.CANDS[cand])
    if paths.cand.name != cand:
        print(f"отказ: пути заданы для {paths.cand.name}, а не {cand}")
        return 2
    if mode == "--check":
        from models_v2.gl3v.lgbm_h22m import check
        return check.main(paths)
    if mode == "--nest":
        from models_v2.gl3v.lgbm_h22m import devequal
        return devequal.main_nest(root, paths)
    if mode == "--dev-equal":
        from models_v2.gl3v.lgbm_h22m import devequal
        return devequal.main(root, paths)
    from models_v2.gl3v.lgbm_h22m import gate
    return gate.main(root, paths)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
