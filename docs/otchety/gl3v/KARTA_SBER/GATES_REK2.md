# GATES — Р5-REK2 (реконструкция W1-A, W9, DRe, RG; взаимодействия DRr, UE, AB), arhitektor, 28.11.2026

Выход — `docs/otchety/gl3v/KARTA_SBER/REKONSTRUKCIYA_2.md`. Новых расчётов нет. Гейты записаны до текста документа.

Своя ошибка: дважды запущена команда с запрещёнными формами шелла (heredoc, `2>&1`). Тело обеих пустое: ничего не выведено и не изменено (документ, разд. 9, отступление 0).

## G1 — по каждой из четырёх серий есть все 7 пунктов задания
CHECK: grep -c "^\*\*7\. Польза по h и риски" docs/otchety/gl3v/KARTA_SBER/REKONSTRUKCIYA_2.md
EXPECT: 4
EVIDENCE: 4

## G2 — разобрано, почему W1-A не сработал на панели
CHECK: grep -c "^### 2.6 Почему W1-A не сработал на панели" docs/otchety/gl3v/KARTA_SBER/REKONSTRUKCIYA_2.md
EXPECT: 1
EVIDENCE: 1

## G3 — свод: от 3 до 5 кандидатных архитектур «ядро + ML-поправка остатка»
CHECK: grep -c "^### А[1-5] " docs/otchety/gl3v/KARTA_SBER/REKONSTRUKCIYA_2.md
EXPECT: число от 3 до 5
EVIDENCE: 5

## G4 — все ссылки на код вида `файл:строка` указывают на существующие файлы
CHECK: grep -o "models_v2/[a-z0-9_/]*\.py" docs/otchety/gl3v/KARTA_SBER/REKONSTRUKCIYA_2.md | sort -u | xargs ls
EXPECT: rc 0, нет «No such file»
EVIDENCE: rc 0; 21 файл выведен, «No such file» нет

## G5 — все ссылки на отчёты указывают на существующие файлы
CHECK: grep -o "docs/otchety/[A-Za-z0-9_/.-]*\.\(md\|csv\)" docs/otchety/gl3v/KARTA_SBER/REKONSTRUKCIYA_2.md | sort -u | xargs ls
EXPECT: rc 0, нет «No such file»
EVIDENCE: rc 0; 34 файла выведены, «No such file» нет

## G6 — опорные числа совпадают с источниками
CHECK: grep -c "0,213957\|−0,290\|0,211398\|−1,688\|0,209528\|−0,885\|0,208741\|−0,376" docs/otchety/gl3v/KARTA_SBER/REKONSTRUKCIYA_2.md; затем grep тех же чисел в `harj_struct/W1/A/REPORT.md`, `W9/X/EVAL_STATS.csv`, `DRE/DRE_HIST.md`, `DRE/RG/RG_REPORT.md`
EXPECT: каждое число есть и в документе, и в своём источнике
EVIDENCE: в документе 13 строк с этими числами. Источники:
- W1/A/REPORT.md — 0,213957: 1, 0,290: 2;
- W9/X/EVAL_STATS.csv строка 10 — 0.211397999 (округляется до 0,211398) и −1.68759560714;
- DRE/DRE_HIST.md — 0,209528: 5, 0,885: 6;
- DRE/RG/RG_REPORT.md — 0,208741: 9, 0,376: 4.

## G7 — значения за 2026 год (даты ≥ 2026-03-02) в документ не перенесены
CHECK: grep -c "2026_F\|2026_до" docs/otchety/gl3v/KARTA_SBER/REKONSTRUKCIYA_2.md
EXPECT: 0
EVIDENCE: 0. Код возврата grep 1 — это норма при отсутствии совпадений.

## G8 — запись только в два файла листа
CHECK: git status --short docs/otchety/gl3v/KARTA_SBER/; ls -la docs/otchety/gl3v/KARTA_SBER/
EXPECT: только REKONSTRUKCIYA_2.md и GATES_REK2.md как новые файлы этого листа
EVIDENCE: каталог целиком не отслеживается (`?? docs/otchety/gl3v/KARTA_SBER/`). Файлы листа: REKONSTRUKCIYA_2.md, GATES_REK2.md. Остальные принадлежат другим листам: KARTA.md, KARTA.csv, GATES.md — 17:51, лист Р5-KARTA; REKONSTRUKCIYA_1.md, GATES_REK1.md — параллельный лист Р5-REK1. Лист их не писал.

## G9 — запрещённые источники не открывались
CHECK: РУЧНОЙ — открытие файла не оставляет следа, проверяемого командой; список прочитанного — разд. 9 документа
EXPECT: `.env`, `test_locked/`, `data/fwd*`, `data/dre_fwd/`, parquet рядов SBER не открывались
EVIDENCE: по списку прочитанного (разд. 9) — не открывались; данные не читались, только код и отчёты

## ABANDON

## Реестр
закрыто 9 из 9 (G9 ручной); ABANDON: 0; pending: 0
