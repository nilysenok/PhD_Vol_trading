"""python3 -m models_v2.gl3v.lgbm_h1g (--sha | --dev-equal | --bars-equal | --leaves | --gate | --check) [--cand H1-5.OBA] [--data-root P] [--threads N≤3]

--sha         sha256 замыкания кода и список модулей (читает только исходники).
--dev-equal   конвейер кандидата на dev (шаги 2017–2021, данные date ≤ 2021-12-31, бары begin < 2021-12-31), побитная сверка с рядами H1A / H1B; успех пишет отметку.
--bars-equal  dev-таблица lx, lx5 загрузчиком этого пакета = сохранённой таблице H1A побитно (бары до 2021-12-30).
--leaves      повтор открытой версии (`--cand H1-5.VOL`): ряд обязан совпасть с сохранённым побитно; деревья и листья 81 модели → `LISTYA.csv`.
--gate        открытие ворот full кандидата с диапазоном (ЕДИНСТВЕННАЯ команда, читающая бары и признаки после 2021); запускает только дирижёр после строки в VOROTA.csv.
--check       пересчёт результата ворот из записанных рядов и сверка; ничего не пишет.
Неизвестный флаг — отказ (rc 2) до любых действий.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from models_v2.gl3v.lgbm_h1f.vorota import Refusal
from models_v2.gl3v.lgbm_h1g import closure, spec

FLAGS = ("--sha", "--dev-equal", "--bars-equal", "--leaves", "--gate", "--check")


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        print(f"ОТКАЗ: {message}; ничего не выполнено\n{__doc__}", file=sys.stderr)
        raise SystemExit(2)


def parser() -> argparse.ArgumentParser:
    ap = _Parser(prog="lgbm_h1g", allow_abbrev=False)
    g = ap.add_mutually_exclusive_group(required=True)
    for f in FLAGS:
        g.add_argument(f, action="store_true")
    ap.add_argument("--cand", default="H1-5.OBA")
    ap.add_argument("--data-root", default=str(spec.EXT))
    ap.add_argument("--threads", type=int, default=3, choices=(1, 2, 3))
    return ap


def _run(a, env) -> int:
    from models_v2.gl3v.lgbm_h1g import bars, dev_equal, gate, vol_leaves
    from models_v2.gl3v.lgbm_h1g.env import Env
    root = Path(a.data_root)
    if a.bars_equal:
        r = bars.equal_to_h1a(root, spec.ROOT / "data/regen/gl3v_lgbm/h1a/FEATURES.parquet")
        bad = [t for t, v in r.items() if v is False]
        print(f"bars-equal: бумаг {len(r) - 1}, строк таблицы H1A {r['rows']}, расходится: {bad or 'нет'}")
        return 1 if bad else 0
    if a.dev_equal:
        if not spec.cand(a.cand).bars:
            raise Refusal(f"{a.cand}: набор без баров — отметку dev-equal пишет пакет lgbm_h1f; здесь только кандидат с диапазоном")
        r = dev_equal.run(a.cand, env or Env("dev", root), out=spec.OUT, threads=a.threads, sha=closure.code_sha())
        print(f"dev-equal {a.cand}: ok={r['ok']} max|Δ ln F|={r['max_dln_f']} по частям {r['parts']} М17 dev ансамбля {r['m17_dev']:.6f} "
              f"(записано {r['m17_dev_expected']}); ключи равны: {r['keys_equal']}; побитно: {r['bitwise']}; код {r['code_sha256']}")
        return 0 if r["ok"] else 1
    if a.leaves:
        r = vol_leaves.run(a.cand, env or Env("full", root), threads=a.threads)
        print(f"leaves {a.cand}: ok={r['ok']} max|Δ ln F|={r['max_dln_f']} по частям {r['parts']}; ключи равны: {r['keys_equal']}; побитно: {r['bitwise']}; "
              f"моделей {r['rows']}\n{r['summary']}")
        return 0
    if a.gate:
        r = gate.gate(a.cand, env or Env("full", root), threads=a.threads)
        print(f"ворота {a.cand}: {'ПРОЙДЕНЫ' if r['passed'] == 'да' else 'НЕ ПРОЙДЕНЫ'}; результат записан в docs/plany/lgbm/vorota/{a.cand}/")
        return 0
    bad = gate.check(a.cand, env or Env("full", root))
    print("\n".join(bad) if bad else f"check {a.cand}: замечаний 0")
    return 1 if bad else 0


def main(argv=None, env=None) -> int:
    a = parser().parse_args(argv)
    if a.sha:
        mods = closure.modules()
        print(f"sha256 замыкания кода: {closure.code_sha(mods)}\nмодулей: {len(mods)}")
        print("\n".join(str(m.relative_to(closure.ROOT)) for m in mods))
        return 0
    try:
        return _run(a, env)
    except Refusal as e:
        print(f"ОТКАЗ: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
