"""Заморозка закрытой модели по толкованию (14) (Ж-312, круг 2, Р2-M7): коммит, sha кода и sha рядов.

`verify` красный (список `red`) только при расхождении рядов: sha файла ряда, файла нет, новый ряд вне заморозки. Числа, пересчитанные из рядов,
сверяет `--check` модели (отчёт против пересборки). Расхождение кода, входов, версий пакетов, файла из коммита — строка предупреждения (`warn`), код возврата не меняется:
иначе нельзя исправить общий код (`common/`), не сломав закрытые модели.
Заморозка не перезаписывается: прежний файл переименовывается с суффиксом до записи нового (`write` отказывает, если файл есть).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

from ..m7 import spec

ROOT = spec.ROOT
VERSION = "m7z-freeze-2"


def sha_of(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p) -> str:
    """Путь относительно корня без разыменования ссылок (в изолированной копии данные — ссылки на боевые файлы)."""
    return str(Path(os.path.abspath(p)).relative_to(ROOT))


def _git(*args: str):
    """Байты стандартного вывода `git -C ROOT …` или None (git нет, коммита нет, файла в коммите нет)."""
    try:
        r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def resolve_commit(ref: str) -> str:
    out = _git("rev-parse", "--verify", f"{ref}^{{commit}}")
    if not out:
        raise ValueError(f"коммит {ref!r} не найден")
    return out.decode().strip()


def blob_sha(commit: str, relpath: str):
    """sha256 файла `relpath` в коммите `commit`; None — файла в коммите нет или git недоступен."""
    b = _git("show", f"{commit}:{relpath}")
    return None if b is None else hashlib.sha256(b).hexdigest()


def build(commit_ref: str, code, series: dict, inputs: dict | None = None, extra: dict | None = None) -> dict:
    """Документ заморозки: коммит (полный хэш), sha кода (`code`) и sha файлов кода в этом коммите (`code_in_commit`, None — файла в коммите нет), sha рядов."""
    commit = resolve_commit(commit_ref)
    files = {rel(f): sha_of(f) for f in code}
    return {"v": VERSION, "commit": commit, "code": files, "code_in_commit": {k: blob_sha(commit, k) for k in files},
            "code_sha": hashlib.sha256("".join(k + v for k, v in sorted(files.items())).encode()).hexdigest(),
            "series": dict(sorted(series.items())), "inputs": dict(sorted((inputs or {}).items())), **(extra or {})}


def write(path: Path, doc: dict) -> None:
    if Path(path).exists():
        raise SystemExit(f"{Path(path).name} уже есть: заморозка не перезаписывается (прежний файл переименовать с суффиксом)")
    Path(path).write_text(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def load(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else None


def verify(fz: dict, series_now: dict, inputs_now: dict | None = None) -> tuple:
    """(red, warn). red — расхождение рядов; warn — изменённый код, входы, файлы вне коммита."""
    red, warn = [], []
    red += [f"ряд {k}: sha не совпал или файла нет" for k, v in fz["series"].items() if series_now.get(k) != v]
    red += [f"новый ряд {k} вне заморозки" for k in series_now if k not in fz["series"]]
    changed = [k for k, v in fz["code"].items() if not (ROOT / k).exists() or sha_of(ROOT / k) != v]
    if changed:
        warn.append("код изменён после заморозки: файлы " + ", ".join(changed))
    if inputs_now is not None:
        diff = [k for k, v in fz.get("inputs", {}).items() if inputs_now.get(k) != v]
        if diff:
            warn.append("входные ряды изменены после заморозки: " + ", ".join(diff))
    pend = [k for k, v in fz["code_in_commit"].items() if v is None or v != fz["code"][k]]
    if pend:
        warn.append(f"файлы заморозки не равны блобам коммита {fz['commit'][:8]} (не закоммичены или правлены после): " + ", ".join(pend))
    bad = [k for k, v in fz["code_in_commit"].items() if v is not None and blob_sha(fz["commit"], k) not in (None, v)]
    if bad:
        warn.append("запись заморозки расходится с блобами коммита (заморозка повреждена): " + ", ".join(bad))
    return red, warn


def report(red: list, warn: list, ok_text: str) -> int:
    """Печатает итог проверки заморозки и возвращает код: 1 — только при `red`."""
    for w in warn:
        print("ПРЕДУПРЕЖДЕНИЕ:", w)
    if red:
        print("ПРОВАЛ:\n" + "\n".join(red))
    else:
        print(ok_text)
    return 1 if red else 0
