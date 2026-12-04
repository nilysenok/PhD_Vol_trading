"""CLI: python3 -m models_v2.gl3v.lgbm_h22a --check|--write|--nest --data-root ROOT.  Неизвестный флаг и --full — отказ без записи."""
from __future__ import annotations

import os
import sys

from models_v2.gl3v.lgbm_h22a import outputs, report

MODES = ("--check", "--write", "--nest")
ROOT_ENV = "H22A_DATA_ROOT"


def parse(a: list) -> tuple:
    """(режим, data-root) или (None, сообщение). Любой иной аргумент — отказ."""
    if "--full" in a:
        return None, "отказ: режим --full в этом листе не запускается (нужен флаг-разрешение docs/plany/lgbm/VOROTA.csv, его нет)"
    root, mode, i = os.environ.get(ROOT_ENV), [], 0
    while i < len(a):
        if a[i] in MODES:
            mode.append(a[i])
        elif a[i] == "--data-root" and i + 1 < len(a):
            root, i = a[i + 1], i + 1
        else:
            return None, f"отказ: неизвестный аргумент {a[i]!r}"
        i += 1
    if len(mode) != 1 or not root:
        return None, "использование: --check | --write | --nest  --data-root ROOT"
    return mode[0], root


def main(a: list) -> int:
    mode, root = parse(a)
    if mode is None:
        print(root)
        return 2
    R = report.build(root)
    m, n = R["meta"].iloc[0], R["nest"]
    print(f"строк dev {m['строк_dev']}, max t⁺ {m['max_t+']}, М17 dev F3 {m['M17_dev_F3']}; входов {len(R['reads'])}")
    print(f"вложение: max |Δ| (w=0, κ=0) = {n['w0_floor0']:.1e}; ранние строки = {n['pit_early']:.1e}; дрейф среднего ln F по датам после среза = {n['market']:.1e}")
    if mode == "--nest":
        return 0 if n["w0_floor0"] == 0.0 and n["pit_early"] == 0.0 and n["market"] <= 1e-12 else 1
    if mode == "--write":
        print("write:", *[p.name for p in outputs.write(R)])
        return 0
    bad = outputs.check(R)
    print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
