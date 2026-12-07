"""python3 -m models_v2.gl3v.lgbm_nh1 (--dev-equal | --dev --vid X | --table | --sha | --full --vid X | --t19 --vid X) [--data-root P] [--threads N≤3]

--dev-equal   вид N (без опоры) на dev = сохранённый ряд H1-5.OBA (|Δ ln F| ≤ 1e-12); успех пишет отметку; без неё числа видов не принимаются.
--dev --vid   вид P | O | PO на dev (шаги 2017–2021, 45 обучений); ряды → data/regen/gl3v_lgbm/nh/h1/.
--table       VIDY.csv / VIDY.md из записанных dev-рядов; вид НЕ выбирается.
--sha         sha256 замыкания кода (для строки VOROTA.csv).
--full --vid  ворота full вида (одноразовая; замок; отказ без строки разрешения дирижёра в docs/plany/lgbm/VOROTA.csv). В листе на реальных данных НЕ запускалась.
--t19 --vid   тест 2019 вида (одноразовая; замок; та же строка разрешения `<имя>.T19`). В листе на реальных данных НЕ запускалась.
Неизвестный флаг — отказ (rc 2) до любых действий.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from models_v2.gl3v.lgbm_nh1 import spec

FLAGS = ("--dev-equal", "--dev", "--table", "--sha", "--full", "--t19")


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        print(f"ОТКАЗ: {message}; ничего не выполнено\n{__doc__}", file=sys.stderr)
        raise SystemExit(2)


def parser() -> argparse.ArgumentParser:
    ap = _Parser(prog="lgbm_nh1", allow_abbrev=False)
    g = ap.add_mutually_exclusive_group(required=True)
    for f in FLAGS:
        g.add_argument(f, action="store_true")
    ap.add_argument("--vid", default=None)
    ap.add_argument("--data-root", default=str(spec.EXT))
    ap.add_argument("--threads", type=int, default=3, choices=(1, 2, 3))
    return ap


def main(argv=None, env=None) -> int:
    a = parser().parse_args(argv)
    from models_v2.gl3v.lgbm_h1f.vorota import Refusal
    try:
        return _run(a, env)
    except Refusal as e:
        print(f"ОТКАЗ: {e}", file=sys.stderr)
        return 1


def _run(a, env) -> int:
    from models_v2.gl3v.lgbm_nh1 import closure, dev, env as E
    if a.sha:
        mods = closure.modules()
        print(f"sha256 замыкания кода: {closure.code_sha(mods)}\nмодулей: {len(mods)}")
        return 0
    if a.table:
        from models_v2.gl3v.lgbm_nh1 import tables
        return tables.write(env or E.Env("dev", Path(a.data_root)))
    if a.dev_equal:
        r = dev.dev_equal(env or E.Env("dev", Path(a.data_root)), threads=a.threads)
        print(f"dev-equal: ok={r['ok']} max|Δ ln F|={r['max_dln_f']} по частям {r['parts']} М17 dev {r['m17_dev']:.6f}; ключи равны {r['keys_equal']}; побитно {r['bitwise']}")
        return 0 if r["ok"] else 1
    if a.dev:
        spec.name(a.vid or "")
        dev.run_dev(a.vid, env or E.Env("dev", Path(a.data_root)), threads=a.threads)
        print(f"dev {a.vid}: готово")
        return 0
    from models_v2.gl3v.lgbm_nh1 import gate
    spec.name(a.vid or "")
    if a.full:
        r = gate.full(a.vid, env or E.Env("full", Path(a.data_root)), threads=a.threads)
        print(f"ворота {r['candidate']}: {'ПРОЙДЕНЫ' if r['passed'] == 'да' else 'НЕ ПРОЙДЕНЫ'}; М17 full {r['m17_full']:.6f}")
        return 0
    r = gate.t19(a.vid, env or E.EnvT19(Path(a.data_root)), threads=a.threads)
    print(f"тест 2019 {r['candidate']}: М17 {r['m17_test']:.6f} (цель {spec.GOAL_T19})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
