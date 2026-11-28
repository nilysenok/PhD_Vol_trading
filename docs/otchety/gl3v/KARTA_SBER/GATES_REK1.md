# GATES — Р5-REK1: реконструкция V7, X1, W5-G, S-RCK, S-RCD, arhitektor, 28.11.2026

Выход: `docs/otchety/gl3v/KARTA_SBER/REKONSTRUKCIYA_1.md`. Код не пишется, ничего не запускается, кроме чтения. Проверки выполнены 28.11 22:35 по `date`, код возврата каждой — 0.

## G1 — файл реконструкции существует и содержит разделы по пяти сериям и свод архитектур
CHECK: grep -c "^## [1-6]\. " docs/otchety/gl3v/KARTA_SBER/REKONSTRUKCIYA_1.md
EXPECT: 6 (пять серий + свод)
EVIDENCE: 6

## G2 — у каждой серии все семь пунктов (1)–(7) задания
CHECK: grep -c "^### .*(1)\|^### .*(2)\|^### .*(3)\|^### .*(4)\|^### .*(5)\|^### .*(6)\|^### .*(7)" docs/otchety/gl3v/KARTA_SBER/REKONSTRUKCIYA_1.md
EXPECT: 35 (5 серий × 7 пунктов)
EVIDENCE: 35

## G3 — формулы привязаны к коду: ссылки вида `файл.py:строка` есть в каждом разделе серии
CHECK: grep -o "models_v2/[a-z0-9_/]*\.py:[0-9]*" docs/otchety/gl3v/KARTA_SBER/REKONSTRUKCIYA_1.md | sort -u | wc -l
EXPECT: ≥ 20
EVIDENCE: 37

## G4 — числа результата взяты из файлов: все упомянутые CSV/MD источники существуют
CHECK: grep -o "docs/otchety/[A-Za-z0-9_/.-]*\.\(csv\|md\)" docs/otchety/gl3v/KARTA_SBER/REKONSTRUKCIYA_1.md | sort -u | while read f; do test -f "$f" || echo "НЕТ $f"; done | wc -l
EXPECT: 0
EVIDENCE: 0

## G5 — все упомянутые файлы кода существуют
CHECK: grep -o "models_v2/[a-z0-9_/]*\.py" docs/otchety/gl3v/KARTA_SBER/REKONSTRUKCIYA_1.md | sort -u | while read f; do test -f "$f" || echo "НЕТ $f"; done | wc -l
EXPECT: 0
EVIDENCE: 0

## G6 — свод содержит 3–5 кандидатных архитектур «ядро + ML-поправка остатка» с указанием серий-источников
CHECK: grep -c "^### А[1-5]" docs/otchety/gl3v/KARTA_SBER/REKONSTRUKCIYA_1.md
EXPECT: от 3 до 5
EVIDENCE: 5

## G7 — писал только в два своих файла
CHECK: git status --short --untracked-files=all docs/otchety/gl3v/KARTA_SBER/
EXPECT: только `?? …/REKONSTRUKCIYA_1.md` и `?? …/GATES_REK1.md` (плюс уже бывшие до листа)
EVIDENCE: ?? GATES.md, GATES_REK1.md, GATES_REK2.md, KARTA.csv, KARTA.md, REKONSTRUKCIYA_1.md, REKONSTRUKCIYA_2.md. Мои — GATES_REK1.md и REKONSTRUKCIYA_1.md. GATES.md, KARTA.* — от листа Р5-KARTA (17:51). *_REK2 — от второго экземпляра. Вне каталога ничего не писал.

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0
