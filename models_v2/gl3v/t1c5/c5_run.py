"""T1 цикл 5 (h = 22): запуск. python3 -W ignore -m models_v2.gl3v.t1c5.c5_run --reg | --dev [ID ...] | --full
--reg — регистрация 6 пар dev одной пачкой ДО расчёта (нужна карточка C5_CARD.md); --dev — ряды dev (все или названные: H1 H2 L1 L2 S1 S2);
--full — ряд full выбранной гипотезы, только если принята на dev (decision.json). Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import json
import sys
import warnings

from models_v2.gl3v.t1 import engine
from models_v2.gl3v.t1c4 import c4_runner as R
from models_v2.gl3v.t1c5 import c5_engine, c5_spec as S

warnings.filterwarnings("ignore", message=".*matmul.*")
CARD = engine.ROOT / "docs/otchety/gl3v/T1/C5/C5_CARD.md"
DOCS = CARD.parent
CYC = R.Cycle(S.CYCLE, CARD, c5_engine, S.PFX, S.draws_of, f"seeds={S.SEEDS};k={S.K_DRAWS};margin={S.MARGIN}")
FLAGS = ("--reg", "--dev", "--full")


def register_dev() -> int:
    return sum(R.register(CYC, sfx, S.H, "dev", role) for sfx, role in S.ITEMS.items())


def run_full() -> int:
    dec = json.loads((DOCS / "decision.json").read_text())
    if not dec.get("selected"):
        print("full не считается: ни одна гипотеза не принята на dev")
        return 1
    sfx = dec["selected"]
    if sfx not in S.HYP:
        print(f"full не считается: {sfx} — не гипотеза, принятая на dev")
        return 1
    R.register(CYC, S.FULL_ID + sfx, S.H, "full", "select")
    R.run(CYC, S.FULL_ID + sfx, S.H, "full")
    return 0


def main(argv: list) -> int:
    flags = [a for a in argv if a.startswith("--")]
    names = [a for a in argv if not a.startswith("--")]
    if not flags or any(a not in FLAGS for a in flags) or (names and flags != ["--dev"]) or any(n not in S.ITEMS for n in names):
        print("флаги:", *FLAGS)
        return 2
    if "--reg" in flags:
        print("зарегистрировано новых пар:", register_dev())
    if "--dev" in flags:
        for sfx in names or list(S.ITEMS):
            R.run(CYC, sfx, S.H, "dev")
    return run_full() if "--full" in flags else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
