# GATES — Р5-KARTA

### G1 — таблица целая
CHECK: python3 -I -c-эквивалент скрипта `scratchpad/chk.py` (csv.reader по KARTA.csv)
EXPECT: header 16, rows 73, BAD нет
EVIDENCE: header 16 rows 73; BAD нет после правки K26 и N01 (повторный запуск без вывода BAD)

### G2 — у каждой строки источник
CHECK: тот же скрипт, печать строк с пустой последней колонкой
EXPECT: no source: []
EVIDENCE: no source: []

### G3 — числа сверены с источниками
CHECK: grep по DRE_HIST.md, S_LINE_FINAL.md, RG_REPORT.md, W9_SUMMARY.csv
EXPECT: DRe 0,209528 / p 0,0481 / −0,885; S-RCK 0,215027 / −0,209; RG-e 0,208741 / −0,376; W9 0,211398
EVIDENCE: все четыре найдены в источниках с этими значениями

### G4 — свод по h1, h5, h22, исключения, перенесённое
CHECK: grep "^### h" и "^## " в KARTA.md
EXPECT: разделы h1, h5, h22, «Исключено», «Уже перенесено», «Не проверено»
EVIDENCE: присутствуют (KARTA.md, разд. 1–4)

### G5 — запись только в KARTA_SBER
CHECK: git status --short | grep -v KARTA_SBER (среди новых файлов моего листа)
EXPECT: новых файлов вне KARTA_SBER нет
EVIDENCE: проверено в финальном git status
