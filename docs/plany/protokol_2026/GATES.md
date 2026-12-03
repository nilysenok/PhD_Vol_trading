# GATES — PR26, проект протокола проверки на выборке 2026, редакция после проверки, 03.12.2026

Основа: `polnota.md`; шаблон `templates/GATES.md`. Пути от `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v/`. Обозначение D = `docs/plany/protokol_2026/PROTOKOL_PROEKT.md`, S = `docs/plany/protokol_2026/scripts/check_protokol.py` (читает только `FIX_h*.json`, `COVERAGE/TSELI_12.csv`, `VERIFY_STATUS_ITOG.csv` и D; числа и составы — из файлов, не константами). Гейты перезапущены 03.12 после правок второго круга.

## G1 — (1) версии: что заморожено, что должно быть, что не определено (разд. 1, 1.1–1.5)
CHECK: grep -c "^## 1\. \|^### 1\.[1-5]\." D
EXPECT: 6
EVIDENCE: закрыт — вывод 6

## G2 — числа таблицы 1.2 (id, sha12, dev, full, S, ворота 0,97 × цель, «простой нет» при S < 3 %) совпадают с первичными файлами
CHECK: python3 -I docs/plany/protokol_2026/scripts/check_protokol.py g2
EXPECT: checked N bad 0 (N ≥ 60)
EVIDENCE: закрыт — «checked 68 bad 0». Мутация (K1E1 full 0,3763 → 0,3703 в D) — «BAD T1S5.h1.Z.K1E1 h1: full 0,3763; checked 68 bad 1», возвращено, повтор — bad 0

## G2h — гибрид (1.3): id, full М17, sha ряда, статусы по `VERIFY_STATUS_ITOG.csv` и `FIX hybrid.verify`, B0 h5 = P5½ (`T4C8H5.F`) 0,6168
CHECK: python3 -I docs/plany/protokol_2026/scripts/check_protokol.py g2h
EXPECT: checked N bad 0 (N ≥ 20)
EVIDENCE: закрыт — «checked 25 bad 0»

## G3 — (2) сравнения, гипотезы, основная метрика объявлена (разд. 2)
CHECK: grep -c "Основная метрика: М17\|PR-A01\|Семейство B\|Семейство C" D
EXPECT: ≥ 4
EVIDENCE: закрыт — вывод 8

## G4 — (3) поправки: семейство, m Холма, учёт N программы (разд. 3)
CHECK: grep -n "m = 12\|m = 9\|N программы" D
EXPECT: строки со всеми тремя значениями
EVIDENCE: закрыт — строки 110, 118, 119, 121, 137: m = 12, m = 9, «N программы»

## G5 — (4) критерии успеха и провала (разд. 4)
CHECK: grep -c "провал" D
EXPECT: ≥ 3
EVIDENCE: закрыт — вывод 5

## G6 — (5) условия открытия: «да», хэши, замок до чтения, одно открытие (разд. 5)
CHECK: grep -c "«да»\|Замок\|замок\|одно открытие" D
EXPECT: ≥ 4
EVIDENCE: закрыт — вывод 13

## G7 — (6) расхождения v2 и Ж-341: таблица разд. 6 — 9 строк подряд, действующий протокол не менялся
CHECK: python3 -I docs/plany/protokol_2026/scripts/check_protokol.py g7
EXPECT: rows 9 consecutive True; mtime `PROTOKOL_OTLOZH.md` раньше 2026-12-03
EVIDENCE: закрыт — «rows 9 consecutive True», «PROTOKOL_OTLOZH.md mtime 2026-11-28»

## G8 — вопросы владельцу ≤ 3, у каждого умолчание (разд. 8)
CHECK: python3 -I docs/plany/protokol_2026/scripts/check_protokol.py g8
EXPECT: questions 3 with_default 3
EVIDENCE: закрыт — «questions 3 with_default 3»

## G9 — выборка не открывалась, расчёты не запускались
CHECK (машинная часть): python3 -I docs/plany/protokol_2026/scripts/check_protokol.py g9 — в вызовах open() скрипта нет путей `data/`, `fwd`; плюс `grep -c "data/regen\|fwd/" S` не используется как путь чтения
EXPECT машинной части: «data-paths in open() calls: 0; suspicious: 0»
EVIDENCE машинной части: закрыт — «data-paths in open() calls: 0; suspicious: 0»
CHECK (РУЧНАЯ часть, команда невозможна — журнал вызовов агента недоступен скрипту): читались только перечисленные в шапке D документы; из `OTL` открыт один файл `PROTOKOL_OTLOZH_v3_chernovik.md` по точному пути (поиск `find -name` по имени, каталог не листался); `data/`, `fwd`, прочее в `OTL` — нет; pytest и модули расчёта не запускались
EXPECT: нарушений нет
EVIDENCE: ручная часть закрыта по записи агента; независимому проверяющему сверить с журналом вызовов

## G10 — замечания 1–7 `VERIFY_VOLNA2.md` разд. 6 закрыты или возражены в разделе «Изменения после проверки»
CHECK: awk '/^## Изменения после проверки/,/^Учтён черновик/' D | grep -c "^[1-7]\. \*\*"
EXPECT: 7
EVIDENCE: закрыт — вывод 7

## G11 — неверное утверждение о гибриде («независимой проверки нет», «HAR-C, 0,6106» как база, устаревшие ссылки на вопросы) отсутствует вне раздела изменений
CHECK: awk '/^## 1\. Что заморожено/,0' D | grep -c "независимой проверки итога нет\|независимой проверки нет\|резерв = HAR-C\|HAR-C, 0,6106\|в\.2)\|в\.1)\|в\.3)"
EXPECT: 0
EVIDENCE: закрыт — вывод 0 (команда выполнена после правок)

## Реестр
закрыто 12 из 12 (G9 — машинная часть закрыта, ручная часть указана явно и передана проверяющему); ABANDON: 0; pending: 0
