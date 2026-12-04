"""CLI: python3 -m models_v2.gl3v.lgbm_h22f --sha | --dev-equal | --gate | --check [--data-root P]. Неизвестный флаг — отказ (rc 2) без записи и чтения.

`--gate` на реальных данных запускает только дирижёр после строки в docs/plany/lgbm/VOROTA.csv (формат — `vorota.py`).
"""
from __future__ import annotations

import sys

from models_v2.gl3v.lgbm_h22f import window as W

MODES = ("--sha", "--dev-equal", "--gate", "--check")
NEED_ROOT = ("--dev-equal", "--gate")


def parse(a: list) -> tuple:
    """(режим, data-root) или (None, сообщение)."""
    mode, root, i = [], None, 0
    while i < len(a):
        if a[i] in MODES:
            mode.append(a[i])
        elif a[i] == "--data-root" and i + 1 < len(a):
            root, i = a[i + 1], i + 1
        else:
            return None, f"отказ: неизвестный аргумент {a[i]!r}"
        i += 1
    if len(mode) != 1 or (mode[0] in NEED_ROOT and not root):
        return None, "использование: --sha | --check | --dev-equal --data-root P | --gate --data-root P"
    return mode[0], root


def main(a: list, paths: W.Paths | None = None) -> int:
    mode, root = parse(a)
    if mode is None:
        print(root)
        return 2
    paths = paths or W.Paths()
    if mode == "--sha":
        from models_v2.gl3v.lgbm_h22f import closure
        print(closure.code_sha())
        return 0
    if mode == "--check":
        from models_v2.gl3v.lgbm_h22f import check
        return check.main(paths)
    if mode == "--dev-equal":
        from models_v2.gl3v.lgbm_h22f import devequal
        return devequal.main(root, paths)
    from models_v2.gl3v.lgbm_h22f import gate
    return gate.main(root, paths)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
