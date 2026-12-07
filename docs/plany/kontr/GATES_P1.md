# GATES_P1 — правила I06 словами (задание `zadaniya/P1_pravila_I06_slovami.md`), 07.12.2026

Файл результата: `docs/plany/kontr/pravila/PAKET_I06_pravila.md`. Базовый `git status --short` до работы (чужие правки, не мои): M GATES_K032.md, ZHURNAL.md, bloki/K-032_blok.md, krug.py, razryv_otkr.py, vorota.py; ?? GATES_K30.md, zadaniya/K30, K31, P1, out/, bez_luchshih.py.

## G1. Восемь нумерованных разделов
CHECK: `grep -c '^## [1-8]\. ' docs/plany/kontr/pravila/PAKET_I06_pravila.md`
EXPECT: 8
EVIDENCE: 8 (07.12.2026 ~12:45)

## G2. Каждое утверждение п. 2–6 помечено номером источника, каждый номер описан в «Источниках формулировок» (файл:строка)
CHECK: python3 (только чтение): множество меток `[Иn]` в разделах 1–7 совпадает с множеством меток в разделе «Источники формулировок»; у каждой метки там есть `файл:строка`; абзацы разделов 2–6 без метки перечислены
EXPECT: used - defined = пусто; defined - used = пусто; без `файл:строка` — 0
EVIDENCE: used-defined [], defined-used [], without file:line []. Абзацы без метки: только две строки формул п. 2.1 (покрыты меткой абзаца 2.1, «x(t) = …», «z(t) = …») и пустой хвост.

## G3. Все поля I06.json — в приложении
CHECK: python3 (только чтение): все листья I06.json (путь без префикса S1./S2.) названы в разделе 8
EXPECT: пропущено 0
EVIDENCE: missing [], листьев 27

## G4. Раздел «Расхождения и неясности» есть
CHECK: `grep -c '^## Расхождения и неясности' docs/plany/kontr/pravila/PAKET_I06_pravila.md`
EXPECT: 1
EVIDENCE: 1 (в разделе 13 пунктов, из них 12 — найденные неясности, п. 13 — «иных расхождений не найдено»)

## G5. Ширина строк таблиц ≤ 60 знаков
CHECK: python3 (только чтение): максимум длины строк, начинающихся с `|`
EXPECT: ≤ 60
EVIDENCE: 57 (после правки одной строки приложения, было 62)

## G6. В `git status --short` добавлены только файлы владения
CHECK: `git status --short | grep -E "PAKET_I06|GATES_P1"` и сравнение с базовым списком
EXPECT: от меня — только `?? docs/plany/kontr/GATES_P1.md` и `?? docs/plany/kontr/pravila/PAKET_I06_pravila.md`
EVIDENCE: grep дал ровно эти две строки. Остальные новые/изменённые файлы в статусе (GATES_K31.md, SVOD_SEMEJSTV*, SEMEJSTVA_VSEH.csv, paket_tablicy.py, svod_semejstv.py, tests/*k30*, *k31*) появились от параллельных агентов, мной не создавались и не менялись.
