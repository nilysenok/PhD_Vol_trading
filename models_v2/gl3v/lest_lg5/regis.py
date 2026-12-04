"""Лестница LG5: регистрация 15 новых id в реестре ДО счёта и запись результатов (`res`). Только через `common.reestr` (с блокировкой); реестр только дополняется.

Новые id (карточка § 8, разд. 15): `.0` и `.K` у A1, A2, A3, A4, A5, A6b (12) и `.0` у A5b, A6, A7 (3). Варианты `.K` у A5b, A6, A7 — прежние `UPR8.LG5.L4`, `C1`, `GF175`:
их регистрация и результат dev уже в реестре, пара не добавляется. Каждая пара — (id, h = 5), scope dev (full — тот же id).
"""
from __future__ import annotations

import sys
from pathlib import Path

from models_v2.gl3v.common import reestr

from . import spec as LS


def _note(sid: str, variant: str) -> str:
    return f"LG5 лестница В2 {sid}.{variant}; карточка {LS.card_sha()[:16]}; входы {LS.inputs_sha()[:16]}; зёрна 42–44; dev t⁺ ≤ 31.12.2021, full 2017–2025 (ворота)"


def planned() -> list:
    """(id, ступень, вариант) 15 новых id."""
    out = []
    for s in LS.STRUCTS:
        out.append((s.zero_id(), s, "0"))
        if s.k_id.startswith("LG5L."):
            out.append((s.k_id, s, "K"))
    return out


def registered(rid: str, path: Path = reestr.REESTR) -> bool:
    return any(r["kind"] == "reg" and r["id"] == rid and r.get("h") == str(LS.H) for r in reestr.read(path))


def register_all(path: Path = reestr.REESTR) -> list:
    """Регистрирует недостающие из 15 id (до счёта); возвращает зарегистрированные сейчас. Дубль — RegistryError реестра."""
    code, out = LS.code_sha(), []
    plan = planned()
    assert len(plan) == 15 and [p[0] for p in plan] == list(LS.NEW_IDS)
    for rid, s, v in plan:
        reestr.register(rid, LS.TEAM, LS.CYCLE, "dev", code, LS.params_sha(s, v), _note(s.sid, v), path, h=LS.H)
        out.append(rid)
    return out


def require_registered(path: Path = reestr.REESTR) -> None:
    miss = [rid for rid, _, _ in planned() if not registered(rid, path)]
    old = [s.k_id for s in LS.STRUCTS if s.rec and not registered(s.k_id, path)]
    if miss or old:
        raise SystemExit(f"не зарегистрировано до счёта: {miss + old}")


def record_results(m17_dev: dict, path: Path = reestr.REESTR) -> list:
    """Строки `res` (М17 dev ступени) для 15 новых id; `m17_dev` — id → число; повтор запрещён реестром."""
    out = []
    for rid, _, _ in planned():
        reestr.record(rid, m17_dev[rid], path, h=LS.H)
        out.append(rid)
    return out


def main(argv: list) -> int:
    if argv == ["--register"]:
        print("\n".join(register_all()))
        return 0
    print("использование: --register", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
