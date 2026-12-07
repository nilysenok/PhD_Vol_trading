"""python3 -m models_v2.gl3v.lgbm_nh [--out КАТАЛОГ]: строит и пишет файлы опоры (12 файлов)."""
from __future__ import annotations

import argparse

from . import zapis


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(zapis.DEFAULT_OUT))
    res = zapis.write_all(ap.parse_args().out)
    for k, v in res.items():
        print(f"{k}: {v} строк")


if __name__ == "__main__":
    main()
