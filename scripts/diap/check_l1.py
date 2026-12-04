#!/usr/bin/env python3
"""Проверка листа L1 (docs/plany/diap/L1_INVENTAR.md).

1. Разделы 1–6 присутствуют (заголовки `## 1.` … `## 6.`).
2. Каждая ссылка вида `путь:строка` или `путь:строка-строка` в обратных кавычках
   указывает на существующий файл и существующую строку.
   Ссылка `c22a4b3:путь:строка` проверяется по версии файла из этого коммита (`git show`).

Запуск из корня копии: python3 scripts/diap/check_l1.py
Печатает OK и возвращает 0, иначе перечень ошибок и 1.
"""
import re
import subprocess
import sys
from pathlib import Path

KOREN = Path(__file__).resolve().parents[2]
DOK = KOREN / "docs/plany/diap/L1_INVENTAR.md"
RAZDELY = 6
SSYLKA = re.compile(
    r"`(?:(?P<rev>[0-9a-f]{7,40}):)?(?P<put>[A-Za-z0-9_./\-]+\.(?:py|md|csv|json|txt|sh)):"
    r"(?P<a>\d+)(?:-(?P<b>\d+))?`"
)

_kesh = {}


def chislo_strok(rev, put):
    kl = (rev, put)
    if kl in _kesh:
        return _kesh[kl]
    if rev:
        r = subprocess.run(["git", "-C", str(KOREN), "show", f"{rev}:{put}"],
                           capture_output=True)
        n = len(r.stdout.decode("utf-8", "replace").splitlines()) if r.returncode == 0 else None
    else:
        f = KOREN / put
        n = len(f.read_text(encoding="utf-8", errors="replace").splitlines()) if f.is_file() else None
    _kesh[kl] = n
    return n


def main():
    oshibki = []
    if not DOK.is_file():
        print(f"нет файла {DOK}")
        return 1
    tekst = DOK.read_text(encoding="utf-8")

    for i in range(1, RAZDELY + 1):
        if not re.search(rf"^## {i}\. \S", tekst, flags=re.M):
            oshibki.append(f"нет раздела «## {i}.»")

    ssylki = list(SSYLKA.finditer(tekst))
    if len(ssylki) < 20:
        oshibki.append(f"ссылок `путь:строка` слишком мало: {len(ssylki)}")
    for m in ssylki:
        rev, put = m.group("rev"), m.group("put")
        a = int(m.group("a"))
        b = int(m.group("b")) if m.group("b") else a
        n = chislo_strok(rev, put)
        metka = m.group(0)
        if n is None:
            oshibki.append(f"{metka}: файл не найден")
        elif a < 1 or b < a or b > n:
            oshibki.append(f"{metka}: строки нет (в файле {n} строк)")

    if oshibki:
        print("\n".join(oshibki))
        print(f"ОШИБОК: {len(oshibki)} (ссылок проверено: {len(ssylki)})")
        return 1
    print(f"OK (разделов {RAZDELY}, ссылок проверено: {len(ssylki)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
