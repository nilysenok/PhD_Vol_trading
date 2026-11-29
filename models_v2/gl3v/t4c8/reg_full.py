"""Р6-K8E, K8-6: регистрация full-пар цикла 8 (`T4C8H<h>.F.full`, scope full) ДО счёта full. Карточки C8 full-пар не перечисляют (разд. 8: «full — только принятая цепочка и B0»), `reg.py` их не умеет и не правится
(`reg.py`, `ladder.py` входят в `code_sha`, (118)); отдельный файл с префиксом `reg` в `code_sha` не входит (`reg.NOT_CODE_PREFIX`).

Пара есть только у принятого на dev h (по единице dev, `run_full.accepted`); непринятый или иная ступень — отказ до записи. `code_sha` — тот же, что у серии `.r2` (`reg.code_sha`: замыкание dev не менялось);
`params_sha` — sha(`reg.params_sha` dev, PIN файлов full, файл единицы dev h). Отказы — до записи: пара уже в реестре, `code_sha` не равен текущему, входы не сходятся с PIN. В N dev цикла (72) full-пары не входят."""
from __future__ import annotations

import hashlib
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c8 import reg as RG, run_full as RF, run_io as IO

CYCLE = "C8"


class NotRegistered(Exception):
    """Сторож: full-пара не зарегистрирована до счёта, sha не сошлись или результат уже записан."""


def params_sha(h: int, out: Path = RF.T4) -> str:
    unit = hashlib.sha256(IO.unit_path(h, out).read_bytes()).hexdigest()
    return hashlib.sha256(f"{RG.params_sha()}:{RF.inputs_sha(h)}:{unit}".encode()).hexdigest()


def note_of(h: int) -> str:
    return f"гибрид цикл 8 h{h}, full 2017–2025 (шкала О), принятая ступень {RF.RECIPE[h]} (пул без параметров); не выбор (70)"


def register(h: int, path: Path = reestr.REESTR, out: Path = RF.T4, dry: bool = False) -> str:
    RF.accepted(h, out)                                                     # непринятый — отказ до записи
    for name in RF.PIN_FULL:
        RF.pinned(name)                                                      # входы по PIN
    sc, sp = RG.code_sha(), params_sha(h, out)
    if any(r["id"] == RF.pair_id(h) and r["h"] == str(h) for r in reestr.read(path)):
        raise reestr.RegistryError(f"{RF.pair_id(h)}: пара уже зарегистрирована")
    if not dry:
        reestr.register(RF.pair_id(h), "T4", CYCLE, "full", sc, sp, note_of(h), path, h=h)
    return RF.pair_id(h)


def guard(h: int, path: Path = reestr.REESTR, out: Path = RF.T4) -> None:
    """Перед счётом: пара в реестре с текущими sha, результата нет."""
    rows = [r for r in reestr.read(path) if r["id"] == RF.pair_id(h) and r["h"] == str(h)]
    reg = [r for r in rows if r["kind"] == "reg"]
    if not reg:
        raise NotRegistered(f"{RF.pair_id(h)}: не зарегистрировано до расчёта")
    if reg[0]["code_sha"] != RG.code_sha() or reg[0]["params_sha"] != params_sha(h, out):
        raise NotRegistered(f"{RF.pair_id(h)}: code_sha или params_sha не совпали с регистрацией")
    if any(r["kind"] == "res" for r in rows):
        raise NotRegistered(f"{RF.pair_id(h)}: результат уже записан, повторный счёт отказан")
