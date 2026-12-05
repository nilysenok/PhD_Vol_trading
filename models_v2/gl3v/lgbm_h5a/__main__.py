"""CLI: python3 -m models_v2.gl3v.lgbm_h5a --sha | --dev-equal --cand H5-7.SREZ --data-root P | --gate --cand H5-7.SREZ --data-root P | --check --cand H5-7.SREZ.
Неизвестный флаг или кандидат — отказ (rc 2) без чтения и записи. `--gate` на реальных данных запускает только дирижёр после строки кандидата в docs/plany/lgbm/VOROTA.csv
(формат: candidate,status,code_sha256,date,note; status = «разрешено»; sha — из `--sha`). `--dev-equal` читает только dev (и ряды теста 2019), пишет dev-ряд версии и отметку с sha кода.
"""
from __future__ import annotations

import sys
from pathlib import Path

from models_v2.gl3v.lgbm_h5a import spec

MODES = ("--sha", "--dev-equal", "--gate", "--check")
USAGE = "использование: --sha | --dev-equal|--gate --cand H5-7.SREZ --data-root P | --check --cand H5-7.SREZ"


def parse(a: list) -> tuple:
    """(режим, data-root, сообщение об отказе)."""
    mode, root, cand, i = [], None, None, 0
    while i < len(a):
        if a[i] in MODES:
            mode.append(a[i])
        elif a[i] in ("--data-root", "--cand") and i + 1 < len(a):
            root, cand = (a[i + 1], cand) if a[i] == "--data-root" else (root, a[i + 1])
            i += 1
        else:
            return None, None, f"отказ: неизвестный аргумент {a[i]!r}"
        i += 1
    if cand is not None and cand != spec.NAME:
        return None, None, f"отказ: неизвестный кандидат {cand!r}; допустим {spec.NAME}"
    if len(mode) != 1 or (mode[0] != "--sha" and cand is None) or (mode[0] in ("--dev-equal", "--gate") and not root):
        return None, None, USAGE
    return mode[0], root, None


def main(a: list, paths: spec.Paths | None = None, ref_fn=None) -> int:
    mode, root, err = parse(a)
    if mode is None:
        print(err)
        return 2
    if mode == "--sha":
        from models_v2.gl3v.lgbm_h5a import closure
        print(f"sha256 замыкания кода: {closure.code_sha()}\nмодулей: {len(closure.files())}")
        return 0
    paths = paths or spec.Paths(root=Path(root) if root else spec.REPO)
    if mode == "--check":
        from models_v2.gl3v.lgbm_h5a import check
        return check.main(paths)
    if mode == "--dev-equal":
        from models_v2.gl3v.lgbm_h5a import devequal, diagref
        return devequal.main(paths, ref_fn or diagref.reference)
    from models_v2.gl3v.lgbm_h5a import gate
    return gate.main(paths)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
