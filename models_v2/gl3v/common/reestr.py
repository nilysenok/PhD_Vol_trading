"""Реестр испытаний программы gl3-v: только дополняется; регистрация ДО расчёта; поиск по id (не по позиции).

Файл REESTR.csv: kind, id, team, cycle, scope, code_sha, params_sha, time, qlike_dev, note.
kind = reg (регистрация до расчёта) или res (результат: qlike_dev, дописывается позже отдельной строкой).
"""
from __future__ import annotations

import csv
import fcntl
import functools
import inspect
import threading
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REESTR = ROOT / "docs/otchety/gl3v/REESTR.csv"
N_PRIOR_CSV = ROOT / "docs/otchety/gl3v/L0/N_PRIOR.csv"
HEADER = ["kind", "id", "team", "cycle", "scope", "h", "code_sha", "params_sha", "time", "qlike_dev", "note"]
COUNTED_SCOPES = ("dev", "full")
HORIZONS = (1, 5, 22)
_HELD = threading.local()


class RegistryError(Exception):
    """Нарушение правил реестра (дубль id, нет регистрации, неверный scope)."""


def read(path: Path = REESTR) -> list[dict]:
    """Все строки реестра как словари; пустой список, если файла нет."""
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _serialized(fn):
    """Одна блокировка (файл-замок рядом с реестром) на всё чтение-проверку-запись публичной операции;
    сам реестр не пересоздаётся и не переоткрывается. Путь — аргумент `path` (позиционный 8-й или именованный)."""
    @functools.wraps(fn)
    def wrapper(*args, **kw):
        bound = inspect.signature(fn).bind(*args, **kw)
        bound.apply_defaults()
        path = Path(bound.arguments["path"])
        held = _HELD.__dict__.setdefault("paths", set())  # повторный вход того же потока (register из record) — без второй блокировки
        if path in held:
            return fn(*args, **kw)
        with open(path.with_name(path.name + ".lock"), "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            held.add(path)
            try:
                return fn(*args, **kw)
            finally:
                held.discard(path)
    return wrapper


def _append(row: dict, path: Path) -> None:
    """Дописывает строку в конец файла (создаёт файл с шапкой); вызывается только под блокировкой `_serialized`."""
    path = Path(path)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        w = csv.writer(f)
        if new:
            w.writerow(HEADER)
        w.writerow([row.get(c, "") for c in HEADER])


def _h(h) -> str:
    """Горизонт как строка '1' | '5' | '22'; иное — RegistryError."""
    if isinstance(h, bool) or str(h) not in {str(x) for x in HORIZONS}:
        raise RegistryError(f"h {h!r}: допустимы {HORIZONS}")
    return str(int(h))


@_serialized
def register(id: str, team: str, cycle: str, scope: str, code_sha: str, params_sha: str,
             note: str = "", path: Path = REESTR, *, h) -> None:
    """Регистрация пары (id, h) ДО расчёта; единица N — пара. RegistryError при дубле пары (по полям id и h),
    h не из (1, 5, 22) или scope не dev/full. Один id на три горизонта — три регистрации."""
    if scope not in COUNTED_SCOPES:
        raise RegistryError(f"scope {scope!r}: допустимы {COUNTED_SCOPES}")
    if not id or not code_sha or not params_sha:
        raise RegistryError("id, code_sha и params_sha обязательны")
    h = _h(h)
    if any(r["kind"] == "reg" and r["id"] == id and r.get("h") == h for r in read(path)):
        raise RegistryError(f"пара ({id!r}, h={h}) уже зарегистрирована")
    _append({"kind": "reg", "id": id, "team": team, "cycle": cycle, "scope": scope, "h": h, "code_sha": code_sha,
             "params_sha": params_sha, "time": datetime.now().isoformat(timespec="seconds"), "note": note}, path)


@_serialized
def record(id: str, qlike_dev: float, path: Path = REESTR, *, h) -> None:
    """Дописывает результат (QLIKE dev) к зарегистрированной паре (id, h). RegistryError: пара не зарегистрирована
    или результат уже есть."""
    h = _h(h)
    rows = read(path)
    reg = [r for r in rows if r["kind"] == "reg" and r["id"] == id and r.get("h") == h]
    if not reg:
        raise RegistryError(f"пара ({id!r}, h={h}) не зарегистрирована")
    if any(r["kind"] == "res" and r["id"] == id and r.get("h") == h for r in rows):
        raise RegistryError(f"результат для ({id!r}, h={h}) уже записан")
    r0 = reg[0]
    _append({"kind": "res", "id": id, "team": r0["team"], "cycle": r0["cycle"], "scope": r0["scope"], "h": h,
             "code_sha": r0["code_sha"], "params_sha": r0["params_sha"],
             "time": datetime.now().isoformat(timespec="seconds"), "qlike_dev": repr(float(qlike_dev))}, path)


def n_prior(path: Path = N_PRIOR_CSV) -> int:
    """N прежних раундов главы 3: сумма n по строкам N_PRIOR.csv с in_n = yes."""
    with open(path, newline="", encoding="utf-8") as f:
        return sum(int(r["n"]) for r in csv.DictReader(f) if r["in_n"] == "yes")


def n_program(path: Path = REESTR, prior: Path = N_PRIOR_CSV) -> int:
    """N программы = число уникальных пар (id, h) зарегистрированных со scope dev или full + n_prior()."""
    pairs = {(r["id"], r.get("h")) for r in read(path) if r["kind"] == "reg" and r["scope"] in COUNTED_SCOPES}
    return len(pairs) + n_prior(prior)
