"""T1 цикл 3: запуск. python3 -m models_v2.gl3v.t1c3.c3_run --reg | --dev | --full
--reg — регистрация 4 пар dev одной пачкой ДО расчёта; --dev — ряды dev и таблицы в docs/otchety/gl3v/T1/C3/;
--full — full только для h, принятых на dev (decision.json); не принято — отказ без расчёта. Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import json
import sys
import warnings

from models_v2.gl3v.t1c3 import c3_runner as R, c3_spec as S, c3_tables as T

warnings.filterwarnings("ignore", message=".*matmul.*")
FLAGS = ("--reg", "--dev", "--full")


def run_dev() -> None:
    for sfx, (cfg, role) in S.ITEMS.items():
        for h in S.H2:
            R.run(S.PFX + sfx, cfg, h, "dev")
    T.write_dev()


def run_full() -> int:
    dec = json.loads((T.DOCS / "decision.json").read_text())
    hs = [h for h in S.H2 if dec[str(h)]["accepted"]]
    if not hs:
        print("full не считается: ступень не принята ни на одном h")
        return 1
    for h in hs:
        cfg, role = S.ITEMS["HARC"]
        i = S.PFX + S.FULL_ID
        R.register(i, cfg, h, "full", "select")
        R.run(i, cfg, h, "full")
    T.write_full(hs)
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
