"""HARJ-H1: регистрация пар (id, h = 1) ступеней «считать» ДО счёта и запись результатов — только через `common/reestr.py` (блокировка, только дополняется).

Единица N — пара (id, h = 1); ступени 1а, 1б, 3, 4, 5 — пять id `LS.H1.*` (карточка, разд. 5). Готовые ступени 1в, 2, 6 — существующие строки реестра (`T1-S4-R1.KL0`, `T1-S5-K1.KL0`, `T1-FULL-FINAL`), заново не регистрируются:
их воспроизведение этим кодом — контроль, а не новое испытание. Scope регистрации — dev (ворота full — того же id; пара одна). Результат — М17 dev (`record`). Тесты передают `path` во временный файл (класс № 226).
"""
from __future__ import annotations

from pathlib import Path

from models_v2.gl3v.common import reestr

from . import spec as S


def rows(path: Path | None = None) -> list:
    return reestr.read(path or reestr.REESTR)


def is_registered(step: S.Step, path: Path | None = None) -> bool:
    return any(r["kind"] == "reg" and r["id"] == step.id and r.get("h") == str(S.H) for r in rows(path))


def register_all(path: Path | None = None) -> list:
    """Регистрация пяти ступеней ДО счёта: sha карточки, кода и входов — в примечании. Если хоть одна уже есть — отказ без записи (частичной регистрации не бывает)."""
    path = path or reestr.REESTR
    if not S.CARD.exists():
        raise SystemExit("карточка LESTNICA_SNIZU.md не записана")
    done = [s.id for s in S.MINE if is_registered(s, path)]
    if done:
        raise SystemExit(f"уже зарегистрированы: {done}")
    code, card, inp = S.code_sha(), S.card_sha(), S.inputs_sha()
    for s in S.MINE:
        note = f"HARJ H1 ступень {s.name}; карточка {card[:16]}; код {code[:16]}; входы {inp[:16]}"
        reestr.register(s.id, S.TEAM, S.CYCLE, "dev", code, S.params_sha(s), note, path=path, h=S.H)
    return [s.id for s in S.MINE]


def need_registered(path: Path | None = None) -> None:
    """Расчёт запрещён, пока не зарегистрированы все пять пар."""
    miss = [s.id for s in S.MINE if not is_registered(s, path)]
    if miss:
        raise SystemExit(f"не зарегистрированы до счёта: {miss}")


def record(step: S.Step, m17_dev: float, path: Path | None = None) -> None:
    reestr.record(step.id, m17_dev, path or reestr.REESTR, h=S.H)


def counts(path: Path | None = None, prior: Path = reestr.N_PRIOR_CSV) -> dict:
    """Число записей: все, наши reg / res (по префиксу), N программы."""
    rs = rows(path)
    mine = [r for r in rs if r["id"].startswith(S.PFX + ".")]
    return {"all": len(rs), "reg": sum(r["kind"] == "reg" for r in mine), "res": sum(r["kind"] == "res" for r in mine),
            "n_program": reestr.n_program(path or reestr.REESTR, prior)}


def check(path: Path | None = None) -> list:
    """Только чтение: пять пар зарегистрированы один раз, sha карточки в регистрации = текущая; если ряд записан — результат один и регистрация раньше ряда."""
    from datetime import datetime  # noqa: PLC0415

    bad, rs = [], rows(path)
    for s in S.MINE:
        reg = [r for r in rs if r["kind"] == "reg" and r["id"] == s.id and r.get("h") == str(S.H)]
        res = [r for r in rs if r["kind"] == "res" and r["id"] == s.id and r.get("h") == str(S.H)]
        if len(reg) != 1:
            bad.append(f"{s.id}: регистраций {len(reg)}")
            continue
        if f"карточка {S.card_sha()[:16]}" not in reg[0]["note"]:
            bad.append(f"{s.id}: sha карточки не совпадает с регистрацией")
        files = [S.series_path(s.n, w) for w in ("dev", "full") if S.series_path(s.n, w).exists()]
        if files and min(p.stat().st_mtime for p in files) < datetime.fromisoformat(reg[0]["time"]).timestamp():
            bad.append(f"{s.id}: ряд записан раньше регистрации")
        if files and len(res) != 1:
            bad.append(f"{s.id}: результатов {len(res)}")
    return bad
