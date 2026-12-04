#!/usr/bin/env python3
"""A: одна команда на всю цепочку проверок подхода A (L7 → L6 → L9 → тесты). Ничего не пишет.

python3 scripts/diap/a_proverka.py

Шаги по порядку (выход L7 должен быть посчитан: `l7_otbory.py --vyhod docs/plany/diap/vyhod/l7`, около 20 минут):
  1. l7_otbory --bez-rascheta --sverka   V0 = эталон L4 (ничего не пишет)
  2. l7_otbory --bez-rascheta --check    таблицы l7_*.csv и раздел «ocenka» манифеста = пересчёт
  3. l6_a_tablicy --check                таблицы l6_*.csv = пересчёт, сверка с файлами печати
  4. l9_otchet --check                   отчёт OTCHET_A.md = сборка из таблиц (если l9_otchet.py есть)
  5. pytest tests/diap -k "not integr"   тесты без долгого интеграционного (L3, около 3 минут)
Строка на шаг и итог «OK» / «НЕ OK»; код возврата 0 — все шаги OK, 1 — хоть один не OK (шаги идут все, чтобы увидеть полную картину).
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VYHOD = "docs/plany/diap/vyhod/l7"


def shagi(root=ROOT):
    """Список (название, команда) в порядке выполнения; шаг l9 — только если скрипт есть."""
    py, s = sys.executable, "scripts/diap"
    out = [("l7 --bez-rascheta --sverka", [py, f"{s}/l7_otbory.py", "--vyhod", VYHOD, "--bez-rascheta", "--sverka"]),
           ("l7 --bez-rascheta --check", [py, f"{s}/l7_otbory.py", "--vyhod", VYHOD, "--bez-rascheta", "--check"]),
           ("l6 --check", [py, f"{s}/l6_a_tablicy.py", "--check"])]
    if (root / s / "l9_otchet.py").exists():
        out.append(("l9 --check", [py, f"{s}/l9_otchet.py", "--check"]))
    out.append(("pytest tests/diap -k 'not integr'", [py, "-m", "pytest", "tests/diap", "-q", "-k", "not integr", "-p", "no:cacheprovider"]))
    return out


def zapustit(spisok, root=ROOT, run=subprocess.run):
    """Выполнить шаги; печатает строку на шаг и итог. Возвращает код возврата (0 — все OK, 1 — иначе)."""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}  # ничего не пишем: ни pyc, ни кэш pytest
    plohie = []
    for imya, cmd in spisok:
        t0 = time.time()
        r = run(cmd, cwd=root, env=env, capture_output=True, text=True)
        ok = r.returncode == 0
        print(f"{'OK' if ok else 'НЕ OK'}: {imya} (код {r.returncode}, {time.time() - t0:.0f} с)", flush=True)
        if not ok:
            plohie.append(imya)
            print("    " + "\n    ".join(((r.stdout or "") + (r.stderr or "")).strip().splitlines()[-6:]), flush=True)
    print("OK" if not plohie else f"НЕ OK: {', '.join(plohie)}")
    return 0 if not plohie else 1


def main():
    return zapustit(shagi())


if __name__ == "__main__":
    sys.exit(main())
