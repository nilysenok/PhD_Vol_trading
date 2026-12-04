#!/usr/bin/env python3
"""Проверка INVENTAR.md: каждый путь из таблицы «Реестр файлов» существует, sha256 совпадает.
Печатает OK и возвращает 0; иначе — список расхождений и код 1.
Самопроверка: python3 scripts/trend/inventar_check.py (без аргументов).
"""
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INV = ROOT / "docs" / "plany" / "trend" / "INVENTAR.md"
ROW = re.compile(r"^\|\s*`([^`]+)`\s*\|\s*([0-9a-f]{64})\s*\|\s*$")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    rows = []
    for line in INV.read_text(encoding="utf-8").splitlines():
        m = ROW.match(line)
        if m:
            rows.append((m.group(1), m.group(2)))
    bad = []
    if not rows:
        bad.append("в INVENTAR.md нет строк реестра (путь, sha256)")
    for rel, want in rows:
        p = ROOT / rel
        if not p.is_file():
            bad.append(f"нет файла: {rel}")
        elif sha256(p) != want:
            bad.append(f"sha не совпал: {rel}")
    if bad:
        print("\n".join(bad))
        print(f"ОШИБКА: {len(bad)} из {len(rows)}")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
