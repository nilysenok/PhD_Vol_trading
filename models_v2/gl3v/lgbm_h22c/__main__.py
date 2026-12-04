"""CLI: python3 -m models_v2.gl3v.lgbm_h22c --check|--write|--nest --data-root ROOT.  Неизвестный флаг и --full — отказ (rc 2) без записи."""
from __future__ import annotations

import os
import sys

from models_v2.gl3v.lgbm_h22c import outputs, run

MODES = ("--check", "--write", "--nest")
ROOT_ENV = "H22C_DATA_ROOT"


def parse(a: list) -> tuple:
    """(режим, data-root) или (None, сообщение). Любой иной аргумент — отказ."""
    if "--full" in a:
        return None, "отказ: режим --full в этом листе не запускается (только dev)"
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
    R = run.build(root)
    m, n = R["meta"].iloc[0], R["nest"]
    print(f"строк dev {m['строк_dev']}, max t⁺ {m['max_t+']}, М17 dev F3 {m['M17_dev_F3']}, S3 {m['M17_dev_S3']}; входов {len(R['reads'])}")
    print(f"вложение: max |Δ| = {max(n['cap_beta_inf'], n['cal_gamma0'], n['s4_off'], n['ens_w0'], n['early_cap']):.2e}; относительная часть после потолка: дрейф {n['cap_relative_drift']:.1e}")
    if mode == "--nest":
        ok = all(n[k] == 0.0 for k in ("cap_beta_inf", "cal_gamma0", "s4_off", "ens_w0", "early_cap")) and n["cap_relative_drift"] <= 1e-12
        return 0 if ok else 1
    if mode == "--write":
        print("write:", *[p.name for p in outputs.write(R)])
        return 0
    bad = outputs.check(R)
    print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
