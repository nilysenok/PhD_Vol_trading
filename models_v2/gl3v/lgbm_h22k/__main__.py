"""CLI: python3 -m models_v2.gl3v.lgbm_h22k --cand H22-18.ENSK1|H22-16.S4K1 --sha | --dev-equal | --gate | --check [--data-root P]; --dev --data-root P (счёт dev обоих кандидатов).
Неизвестный флаг или кандидат — отказ (rc 2) без записи и чтения.

`--gate` на реальных данных запускает только дирижёр после строки кандидата в docs/plany/lgbm/VOROTA.csv (формат — `lgbm_h22f/vorota.py`). `--sha` печатает sha замыкания кода (общий для обоих кандидатов).
"""
from __future__ import annotations

import sys

from models_v2.gl3v.lgbm_h22k import window as W

MODES = ("--sha", "--dev", "--dev-equal", "--gate", "--check")
NEED_ROOT = ("--dev", "--dev-equal", "--gate")
NO_CAND = ("--sha", "--dev")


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
        return None, "использование: --sha | --dev --data-root P | --cand K --check | --cand K --dev-equal --data-root P | --cand K --gate --data-root P", None
    return mode[0], root, cand


def main(a: list, paths: W.Paths | None = None) -> int:
    mode, root, cand = parse(a)
    if mode is None:
        print(root)
        return 2
    if mode == "--sha":
        from models_v2.gl3v.lgbm_h22k import closure
        print(closure.code_sha())
        return 0
    if mode == "--dev":
        from models_v2.gl3v.lgbm_h22k import dev
        return dev.main(root, {n: W.Paths(c) for n, c in W.CANDS.items()} if paths is None else {paths.cand.name: paths})
    paths = paths or W.Paths(W.CANDS[cand])
    if paths.cand.name != cand:
        print(f"отказ: пути заданы для {paths.cand.name}, а не {cand}")
        return 2
    if mode == "--check":
        from models_v2.gl3v.lgbm_h22k import check
        return check.main(paths)
    if mode == "--dev-equal":
        from models_v2.gl3v.lgbm_h22k import devequal
        return devequal.main(root, paths)
    from models_v2.gl3v.lgbm_h22k import gate
    return gate.main(root, paths)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
