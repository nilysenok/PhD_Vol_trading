"""Гейт G7: основание порогов В3 — арифметика и источник (только чтение отчётной таблицы T4/MOSHCHNOST.md и текста карточки).

Запуск: python3 -I docs/plany/lestnicy/HJ1/scripts/gate_g7.py [корень]
Печатает MDE, пороги MDE x sqrt(5), MDE x sqrt(17) и число вхождений в источнике и в карточке; код возврата 1 при расхождении.
"""
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[5]
src = (ROOT / "docs/otchety/gl3v/T4/MOSHCHNOST.md").read_text(encoding="utf-8")
doc = (ROOT / "docs/plany/lestnicy/HJ1/LESTNICA.md").read_text(encoding="utf-8")
mde = 1.63
y, t = round(mde * 5 ** 0.5, 2), round(mde * 17 ** 0.5, 2)
n_mde = len(re.findall(r"1,63", src))
n_1262 = len(re.findall(r"\| 1262 \|", src))
print(f"MDE {mde}; пороги {y} {t}; в источнике «1,63»: {n_mde}, строк «| 1262 |»: {n_1262}; «Видимые числа» в карточке: {doc.count('Видимые числа')}")
ok = (y, t) == (3.64, 6.72) and n_mde >= 1 and n_1262 >= 1 and doc.count("Видимые числа") == 1 and "3,64" in doc and "6,72" in doc
print("g7:", "ok" if ok else "НЕСОВПАДЕНИЕ")
sys.exit(0 if ok else 1)
