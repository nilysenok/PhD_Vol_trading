"""LEST HJ1: регистрация 12 ступеней до счёта и запись результатов — только через `common/reestr.py` (блокировка, только дополняется). Реестр этой копии: `docs/otchety/gl3v/REESTR.csv`.

Единица N — пара (id, h = 1); ступени S01–S12 — 12 id `UPR12.HJ1.*`; S13 K1E1 и FINAL — существующие строки, заново не регистрируются; S14 Cj не регистрируется (карточка, разд. 5).
Scope регистрации — dev (счёт full — ворота тех же id; пара одна). Результат — М17 dev ступени (`record`). Тесты передают `path` во временный файл (класс № 226).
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
    """Регистрация S01–S12 ДО счёта: sha карточки, кода, входов — в примечании. Если хоть одна уже есть — отказ без записи (частичной регистрации не бывает)."""
    path = path or reestr.REESTR
    if not S.CARD.exists():
        raise SystemExit("карточка LESTNICA.md не записана")
    done = [s.id for s in S.STEPS if is_registered(s, path)]
    if done:
        raise SystemExit(f"уже зарегистрированы: {done}")
    code, card, inp = S.code_sha(), S.card_sha(), S.inputs_sha()
    for s in S.STEPS:
        note = f"LEST HJ1 {s.name} S{s.n:02d}; допуск HAR-J: {'да' if s.admitted else 'нет (справочно)'}; карточка {card[:16]}; входы {inp[:16]}"
        reestr.register(s.id, S.TEAM, S.CYCLE, "dev", code, S.params_sha(s), note, path=path, h=S.H)
    return [s.id for s in S.STEPS]


def need_registered(step: S.Step, path: Path | None = None) -> None:
    if not is_registered(step, path):
        raise SystemExit(f"{step.id} не зарегистрирована до счёта")


def record(step: S.Step, m17_dev: float, path: Path | None = None) -> None:
    reestr.record(step.id, m17_dev, path or reestr.REESTR, h=S.H)


def counts(path: Path | None = None, prior: Path = reestr.N_PRIOR_CSV) -> dict:
    """Число записей: все, наши reg / res, N программы."""
    rs = rows(path)
    mine = [r for r in rs if r["id"].startswith(S.PFX + ".")]
    return {"all": len(rs), "reg": sum(r["kind"] == "reg" for r in mine), "res": sum(r["kind"] == "res" for r in mine), "n_program": reestr.n_program(path or reestr.REESTR, prior)}


def check(path: Path | None = None) -> list:
    """Только чтение: 12 пар зарегистрированы, у каждой один результат, регистрация раньше любого ряда; sha карточки в регистрации = текущая."""
    bad, rs = [], rows(path)
    for s in S.STEPS:
        reg = [r for r in rs if r["kind"] == "reg" and r["id"] == s.id]
        res = [r for r in rs if r["kind"] == "res" and r["id"] == s.id]
        if len(reg) != 1:
            bad.append(f"{s.id}: регистраций {len(reg)}")
            continue
        if f"карточка {S.card_sha()[:16]}" not in reg[0]["note"]:
            bad.append(f"{s.id}: sha карточки не совпадает с регистрацией")
        files = [S.series_path(s.name, w) for w in ("dev", "full") if S.series_path(s.name, w).exists()]
        if files and min(p.stat().st_mtime for p in files) < _ts(reg[0]["time"]):
            bad.append(f"{s.id}: ряд записан раньше регистрации")
        if files and len(res) != 1:
            bad.append(f"{s.id}: результатов {len(res)}")
    return bad


def _ts(iso: str) -> float:
    from datetime import datetime  # noqa: PLC0415
    return datetime.fromisoformat(iso).timestamp()  # время регистрации усечено до секунды вниз — проверка «ряд позже» не ослаблена
