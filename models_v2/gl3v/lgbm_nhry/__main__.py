"""python3 -m models_v2.gl3v.lgbm_nhry (--h1t19 --vid PO|P | --build | --check) [--data-root P] [--threads N≤3]

--h1t19 --vid  повтор прогона теста 2019 h1 ради ряда (замков ворот не трогает; приём — М17 равна записанной до 1e-9).
--build        сборка пакета рядов и потерь в data/regen/gl3v_lgbm/nh/ryady/ (обучений нет), README/SHA256SUMS/KLYUCHI_HARJ в docs/plany/lgbm/nh/ryady/.
--t19a         ряд и потери h5 теста 2019 с дообучением (`H5-T3.P.A`) из `nh/t19r/` в пакет + суммы (6 новых файлов; прежние не трогаются).
--docs         README, записка, указатель `BAZOVYE` из готовых файлов (данные не пишутся).
--check        М17 по файлам потерь = числа ворот до 6 знаков (чтение А), чтение Б рядом; ключи против HAR-J.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from models_v2.gl3v.lgbm_nhry import spec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="lgbm_nhry", allow_abbrev=False)
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("--h1t19", "--build", "--check", "--t19a", "--docs"):
        g.add_argument(f, action="store_true")
    ap.add_argument("--vid", default=None)
    ap.add_argument("--data-root", default=str(spec.REPO.parent / "PhD_Vol_trading_gl3v"))
    ap.add_argument("--threads", type=int, default=3, choices=(1, 2, 3))
    a = ap.parse_args(argv)
    if a.h1t19:
        from models_v2.gl3v.lgbm_nh1 import env as E
        from models_v2.gl3v.lgbm_nhry import h1t19
        m = h1t19.run(a.vid or "", E.EnvT19(Path(a.data_root)), threads=a.threads)
        print(f"повтор h1 т2019 {a.vid}: М17 теста {m['m17_test']:.9f} (записано {m['recorded'][0]:.9f}), валидация {m['m17_val2018']:.9f} (записано {m['recorded'][1]:.9f}); Δ {m['delta']}; строк ряда {m['rows']}")
        return 0
    if a.build:
        from models_v2.gl3v.lgbm_nhry import build
        return build.main()
    if a.t19a:
        from models_v2.gl3v.lgbm_nhry import t19a
        return t19a.main()
    if a.docs:
        from models_v2.gl3v.lgbm_nhry import y2026
        y2026.write_docs()
        return 0
    from models_v2.gl3v.lgbm_nhry import bazovye, sverka, y2026
    return sverka.main() or y2026.check() or bazovye.check()  # после сверки full и теста 2019 — строки 2026 года (В34-RYADY2; сборка — `python3 -m models_v2.gl3v.lgbm_nhry.y2026 --build`)


if __name__ == "__main__":
    sys.exit(main())
