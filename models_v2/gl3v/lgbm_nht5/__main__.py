"""python3 -m models_v2.gl3v.lgbm_nht5 order | table | reads | --sha | --val18 [--data-root P] | --t19 --cand X [--dry] [--data-root P]

--val18  четыре члена h5 (N, P, O, PO; обучение ≤ 31.12.2017) → 28 кандидатов → М17 валидации 2018, таблица `VAL18_SMESI.csv/.md` и «по правилу: X». Строки 2019 года не оцениваются, цели не читаются.
--t19    одноразовый тест 2019 кандидата X (замок; отказ без строки «разрешено» в docs/plany/lgbm/VOROTA.csv для `H5-T2.<X>.t19` с sha из `--sha`). Запускает только дирижёр.
--dry    с `--t19`: путь до границы оценки 2019 года на настоящих данных без потерь 2019 года, без замка и без VOROTA.
Неизвестный флаг — отказ (rc 2) до любых действий.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from models_v2.gl3v.lgbm_nht5 import spec


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        print(f"ОТКАЗ: {message}; ничего не выполнено\n{__doc__}", file=sys.stderr)
        raise SystemExit(2)


def cmd_order() -> int:
    card = (spec.DOC / "KARTOCHKA.md").stat().st_mtime
    files = [p for p in spec.OUT.glob("*") if p.is_file()]
    ok = (first := min((p.stat().st_mtime for p in files), default=None)) is None or card < first
    print(f"карточка раньше первого файла счёта: {ok}")
    return 0 if ok else 1


def parser() -> argparse.ArgumentParser:
    ap = _Parser(prog="lgbm_nht5", allow_abbrev=False)
    ap.add_argument("cmd", nargs="?", choices=("order", "table", "reads"))
    for f in ("--sha", "--val18", "--t19", "--dry"):
        ap.add_argument(f, action="store_true")
    ap.add_argument("--cand", default=None)
    ap.add_argument("--data-root", default=str(spec.EXT))
    return ap


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    if a.sha:
        from models_v2.gl3v.lgbm_nht5 import t19
        print(f"sha256 кода: {t19.code_sha()}")
        return 0
    if a.val18:
        from models_v2.gl3v.lgbm_nht5 import val18
        return val18.cmd_val18(Path(a.data_root))
    if a.t19:
        return cmd_t19(a)
    if a.cmd == "order":
        return cmd_order()
    if a.cmd in ("table", "reads"):
        from models_v2.gl3v.lgbm_nht5 import val18
        return val18.cmd_table() if a.cmd == "table" else val18.cmd_reads()
    parser().error("команда?")
    return 2


def cmd_t19(a) -> int:
    from models_v2.gl3v.lgbm_nht5 import t19
    if not a.cand:
        parser().error("--t19 требует --cand X")
    try:
        r = t19.run(a.cand, Path(a.data_root), dry=a.dry)
    except t19.Refusal as e:
        print(f"отказ --t19 (данные не читались или замок оставлен, подробности в сообщении): {e}", file=sys.stderr)
        return 3
    if a.dry:
        print(f"сухой прогон {r['candidate']}: " + "; ".join(f"{n} М17 вал.18 {v['m17_val18']:.6f} (строк {v['rows']}, Δ к таблице {v['diff_to_table']})" for n, v in r["val"].items())
              + f"; убрано строк 2019 из памяти {r['rows_2019_removed_from_memory']} (без опоры {r['rows_2019_without_opora']}); потерь 2019 нет; нарушений чтения {len(r['reads_problems'])}")
    else:
        print(f"{r['candidate']}: М17 теста 2019 {r['m17_t19']:.6f} (цель ≤ {r['goal']}), валидация 2018 {r['m17_val18']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
