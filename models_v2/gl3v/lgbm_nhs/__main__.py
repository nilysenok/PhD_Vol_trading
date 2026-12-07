"""python3 -m models_v2.gl3v.lgbm_nhs (--table | --sha | --full --forma X --h N | --t19 --forma X --h N) [--data-root P]

--table             FORMY.csv / FORMY.md и траектория веса на dev (формы D, P, P+S, D+S; выбора формы нет).
--sha               sha256 замыкания кода (для строки VOROTA.csv).
--full --forma --h  ворота full формы PS | DS на готовом ряде ворот базы (одноразовая; замок; отказ без строки «разрешено» в docs/plany/lgbm/VOROTA.csv). Слой накладывается, обучений нет.
--t19  --forma --h  тест 2019 той же формы (одноразовая; замок; строка `<имя>.t19`). Нужен ряд базы теста 2019 со строками 2018 и 2019 годов (см. gate.py).
Неизвестный флаг — отказ (rc 2) до любых действий. На настоящих данных ворота в листе не запускались.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from models_v2.gl3v.lgbm_nhs import spec


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        print(f"ОТКАЗ: {message}; ничего не выполнено\n{__doc__}", file=sys.stderr)
        raise SystemExit(2)


def parser() -> argparse.ArgumentParser:
    ap = _Parser(prog="lgbm_nhs", allow_abbrev=False)
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("--table", "--sha", "--full", "--t19"):
        g.add_argument(f, action="store_true")
    ap.add_argument("--forma", default=None, choices=spec.FORMS)
    ap.add_argument("--h", type=int, default=None, choices=spec.HORIZONS)
    ap.add_argument("--data-root", default=str(spec.EXT))
    return ap


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    from models_v2.gl3v.lgbm_nhs import gate
    try:
        return _run(a, gate)
    except gate.Refusal as e:
        print(f"ОТКАЗ: {e}", file=sys.stderr)
        return 1


def _run(a, gate) -> int:
    if a.sha:
        print(f"sha256 замыкания кода: {gate.code_sha()}")
        return 0
    if a.table:
        from models_v2.gl3v.lgbm_nhs import source, tables
        return tables.write(source.build_ctx(Path(a.data_root)))
    if a.forma is None or a.h is None:
        raise gate.Refusal("нужны --forma и --h")
    r = gate.full(a.h, a.forma) if a.full else gate.t19(a.h, a.forma)
    print(f"{r['candidate']}: М17 {r['m17']:.6f}; средний вес {r['w_mean']:.4f}; строк {r['n']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
