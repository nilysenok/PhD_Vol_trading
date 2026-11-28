"""python3 -m models_v2.gl3v.t2019 --register | --rerun | --write | --check"""
from __future__ import annotations

import argparse
import sys

from . import run


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("register", "rerun", "write", "check"):
        g.add_argument(f"--{f}", action="store_true")
    a = ap.parse_args(argv)
    if a.register:
        print(f"зарегистрировано новых пар: {run.register()}")
    elif a.rerun:
        for x in run.rerun():
            print(x)
    elif a.write:
        run.write()
        print("T2019.csv, T2019.md и ряды записаны")
    else:
        bad = run.check()
        print("\n".join(bad) if bad else "T2019 --check: ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
