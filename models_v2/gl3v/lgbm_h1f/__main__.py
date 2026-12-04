"""python3 -m models_v2.gl3v.lgbm_h1f (--sha | --dev-equal | --gate | --check) [--cand H1-5.VOL] [--data-root P] [--threads N≤3]

--sha        sha256 замыкания кода и список модулей (ничего не читает, кроме исходников).
--dev-equal  конвейер на dev (шаги 2017–2021, предикат date ≤ 2021-12-31 при чтении), побитная сверка с рядами H1A / H1B; успех пишет отметку.
--gate       открытие ворот full (ЕДИНСТВЕННАЯ команда, читающая 2022–2025); запускает только дирижёр после строки в docs/plany/lgbm/VOROTA.csv.
--check      пересчёт результата из записанного ряда и сверка; ничего не пишет.
Неизвестный флаг — отказ (rc 2) до любых действий.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from models_v2.gl3v.lgbm_h1f import closure, spec
from models_v2.gl3v.lgbm_h1f.vorota import Refusal


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        print(f"ОТКАЗ: {message}; ничего не выполнено\n{__doc__}", file=sys.stderr)
        raise SystemExit(2)


def parser() -> argparse.ArgumentParser:
    ap = _Parser(prog="lgbm_h1f", allow_abbrev=False)
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("--sha", "--dev-equal", "--gate", "--check"):
        g.add_argument(f, action="store_true")
    ap.add_argument("--cand", default="H1-5.VOL")
    ap.add_argument("--data-root", default=str(spec.EXT))
    ap.add_argument("--threads", type=int, default=3, choices=(1, 2, 3))
    return ap


def main(argv=None, env=None) -> int:
    a = parser().parse_args(argv)
    if a.sha:
        mods = closure.modules()
        print(f"sha256 замыкания кода: {closure.code_sha(mods)}\nмодулей: {len(mods)}")
        print("\n".join(str(m.relative_to(closure.ROOT)) for m in mods))
        return 0
    from models_v2.gl3v.lgbm_h1f import dev_equal, gate, real
    try:
        if a.dev_equal:
            r = dev_equal.run(a.cand, env or real.Env("dev", Path(a.data_root)), threads=a.threads)
            print(f"dev-equal {a.cand}: ok={r['ok']} max|Δ ln F|={r['max_dln_f']} по частям {r['parts']} М17 dev ансамбля {r['m17_dev']:.6f} "
                  f"(записано {r['m17_dev_expected']}); ключи равны: {r['keys_equal']}; побитно: {r['bitwise']}; код {r['code_sha256']}")
            return 0 if r["ok"] else 1
        if a.gate:
            r = gate.gate(a.cand, env or real.Env("full", Path(a.data_root)), threads=a.threads)
            print(f"ворота {a.cand}: {'ПРОЙДЕНЫ' if r['passed'] == 'да' else 'НЕ ПРОЙДЕНЫ'}; результат записан в docs/plany/lgbm/vorota/{a.cand}/")
            return 0
        bad = gate.check(a.cand, env or real.Env("full", Path(a.data_root)))
        print("\n".join(bad) if bad else f"check {a.cand}: замечаний 0")
        return 1 if bad else 0
    except Refusal as e:
        print(f"ОТКАЗ: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
