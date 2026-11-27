"""T1 C3B_ADD1: запуск сильного контроля HAR-C (после просмотра). python3 -W ignore -m models_v2.gl3v.t1c3b.ad_run --reg | --dev [RC|SC ...]
--reg — регистрация 4 пар dev (RC, SC × h = 5, 22) одной пачкой ДО расчёта (нужна карточка C3B_ADD1_CARD.md); --dev — ряды dev. Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import sys
import warnings

from models_v2.gl3v.t1 import engine
from models_v2.gl3v.t1c3b import ad_engine as E, cb_spec
from models_v2.gl3v.t1c4 import c4_runner as R

warnings.filterwarnings("ignore", message=".*matmul.*")
CARD = engine.ROOT / "docs/otchety/gl3v/T1/C3B/C3B_ADD1_CARD.md"
DOCS = CARD.parent
CYC = R.Cycle(E.CYCLE, CARD, E, E.PFX, E.draws, f"seed={cb_spec.SEED};k={cb_spec.K_DRAWS};margin={cb_spec.MARGIN}")


def register_dev() -> int:
    return sum(R.register(CYC, sfx, h, "dev", role) for sfx, role in E.ITEMS.items() for h in E.H2)


def main(argv: list) -> int:
    flags = [a for a in argv if a.startswith("--")]
    names = [a for a in argv if not a.startswith("--")]
    if not flags or any(a not in ("--reg", "--dev") for a in flags) or (names and flags != ["--dev"]) or any(n not in E.ITEMS for n in names):
        print("флаги: --reg | --dev [RC|SC ...]")
        return 2
    if "--reg" in flags:
        print("зарегистрировано новых пар:", register_dev())
    if "--dev" in flags:
        for sfx in names or list(E.ITEMS):
            for h in E.H2:
                R.run(CYC, sfx, h, "dev")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
