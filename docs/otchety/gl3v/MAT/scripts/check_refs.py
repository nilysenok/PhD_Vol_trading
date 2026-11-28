"""Проверка ссылок `путь:строка` в разделе N документа OPISANIYA.md.

Запуск: python3 check_refs.py <номер раздела | all>
Раздел — от заголовка «## N.» до следующего «## ». Ссылка — `путь:N` или `путь:N-M` в обратных кавычках.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
DOC = ROOT / "docs/otchety/gl3v/MAT/OPISANIYA.md"
REF = re.compile(r"`([\w./\-]+\.(?:py|md|json|csv|txt)):(\d+)(?:-(\d+))?`")


def sections(text):
    parts = re.split(r"(?m)^## ", text)
    out = {}
    for p in parts[1:]:
        m = re.match(r"(\d+)\.", p)
        if m:
            out[m.group(1)] = p
    return out


def check(body):
    bad, n = [], 0
    for path, a, b in REF.findall(body):
        n += 1
        f = ROOT / path
        if not f.is_file():
            bad.append(f"нет файла {path}")
            continue
        total = len(f.read_text(encoding="utf-8", errors="replace").splitlines())
        hi = int(b) if b else int(a)
        if int(a) < 1 or hi > total or hi < int(a):
            bad.append(f"{path}:{a}-{b} вне 1..{total}")
    return n, bad


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    secs = sections(DOC.read_text(encoding="utf-8"))
    keys = sorted(secs, key=int) if arg == "all" else [arg]
    rc = 0
    for k in keys:
        if k not in secs:
            print(f"раздел {k}: нет")
            rc = 1
            continue
        n, bad = check(secs[k])
        if n < 3:
            bad.append(f"ссылок {n} < 3")
        print(f"раздел {k}: ссылок {n}, ошибок {len(bad)}")
        for b in bad:
            print("  ", b)
        rc |= bool(bad)
    print("OK" if rc == 0 else "FAIL")
    return rc


if __name__ == "__main__":
    sys.exit(main())
