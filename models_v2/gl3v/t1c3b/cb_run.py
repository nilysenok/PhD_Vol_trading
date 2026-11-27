"""T1 цикл 3B: запуск. python3 -m models_v2.gl3v.t1c3b.cb_run --reg | --dev | --full
--reg — регистрация 4 пар dev одной пачкой ДО расчёта (нужна карточка C3B_CARD.md); --dev — ряды dev и таблицы в docs/otchety/gl3v/T1/C3B/;
--full — full только для h = 5 и только если принято на dev (decision.json); иначе — отказ без расчёта. Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import json
import sys
import warnings

from models_v2.gl3v.t1c3b import cb_runner as R, cb_spec as S, cb_tables as T

warnings.filterwarnings("ignore", message=".*matmul.*")
FLAGS = ("--reg", "--dev", "--full")
FULL_H = 5  # full — только основной горизонт; h = 22 — справочно


def run_dev() -> None:
    for sfx, role in S.ITEMS.items():
        for h in S.H2:
            R.run(S.PFX + sfx, h, "dev", role)
    T.write_dev()


def run_full() -> int:
    dec = json.loads((T.DOCS / "decision.json").read_text())
    if not dec[str(FULL_H)]["accepted"]:
        print("full не считается: ступень не принята на dev (h = 5)")
        return 1
    i = S.PFX + S.FULL_ID
    R.register(i, FULL_H, "full", "select")
    R.run(i, FULL_H, "full", "select")
    T.write_full([FULL_H])
    return 0


def main(argv: list) -> int:
    if not argv or any(a not in FLAGS for a in argv):
        print("флаги:", *FLAGS)
        return 2
    T.DOCS.mkdir(parents=True, exist_ok=True)
    if "--reg" in argv:
        print("зарегистрировано новых пар:", R.register_dev())
    if "--dev" in argv:
        run_dev()
    if "--full" in argv:
        return run_full()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
