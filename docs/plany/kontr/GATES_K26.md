# GATES K26 — доля совпавших знаков по семействам (06.12.2026)

Файл тестов: `tests/test_kontr_pr_k26_otchet.py`. Ручных гейтов нет.

## G1 таблица по семействам: известный ответ, сумма = общая доля
CHECK: python3 -m pytest tests/test_kontr_pr_k26_otchet.py -q -p no:cacheprovider
EXPECT: 7 passed
EVIDENCE: 7 passed in 0.39s (test_izvestnyj_otvet…, test_summa_po_semejstvam…) — ЗАКРЫТ

## G2 мутанты ловятся (только S1; знаменатель = все открытые)
CHECK: то же, тесты test_mutant_*
EXPECT: passed
EVIDENCE: оба passed в том же прогоне — ЗАКРЫТ

## G3 ошибки: вариант не в файле (с именем), нет файла
CHECK: то же, тесты test_oshibka_*
EXPECT: passed
EVIDENCE: passed в том же прогоне — ЗАКРЫТ

## G4 ширина строк блока <= 60, длиннее — ошибка
CHECK: то же, test_shirina_*
EXPECT: passed
EVIDENCE: passed в том же прогоне — ЗАКРЫТ

## G5 отчёт круга 12 на настоящих csv: отличие от OTCHET_12.md — только новый блок
CHECK: python3 -m moex_volatility.kontr.pravila.otchet --krug 12 --out <scratchpad>/k26/o --vhod docs/plany/kontr/pravila; diff
EXPECT: rc=0; diff — только добавленные строки
EVIDENCE: rc=0; diff `218a219,229` — 11 добавленных строк блока, «все 39 9/39 9/39 9/39» = прежняя «S1: 9 из 39…» — ЗАКРЫТ

## G6 тесты отчёта зелёные, прежние не правлены
CHECK: pytest k19 k20 k21 k26
EXPECT: все passed
EVIDENCE: k26 — 7 passed; k19/k20/k21 — 13 failed, 7 passed: FileNotFoundError SEMEJSTVA_OTCHETA.csv в временных каталогах (их фикстуры файла не создают; правка запрещена заданием). Прежние тесты не правлены. НЕ ЗАКРЫТ — конфликт, решение за дирижёром

## G7 git status: только файлы владения
CHECK: git status --short
EXPECT: otchet.py, otchet_semejstva.py, k26 тест, OTCHET_FORMAT_K26.md, GATES_K26.md
EVIDENCE: M otchet.py; ?? GATES_K26.md, otchet_semejstva.py, test_kontr_pr_k26_otchet.py, OTCHET_FORMAT_K26.md (+ чужой неотслеживаемый out/) — ЗАКРЫТ
