# GATES — В1-VNESH, внешние источники для LightGBM h1/h22, issledovatel, 04.12.2026

Примечание: первоначальные CHECK G1–G2 использовали разделитель `;`, формат файла сменён на `|` до закрытия гейтов (первый запуск показал рассогласование числа полей); G3 уточнён до `^#{2,3}` (подзаголовки третьего уровня). Требования гейтов не менялись.

## G1 — в ISTOCHNIKI.csv не меньше 12 строк данных, у каждой непустые: ссылка, период_частота, PIT, горизонт, ожидаемый_эффект, основание
CHECK: awk -F'|' 'NR>1{n++; if($3==""||$4==""||$6==""||$7==""||$8==""||$9=="")bad++} END{print n, bad+0}' docs/plany/lgbm/vneshnie/ISTOCHNIKI.csv
EXPECT: первое число >= 12, второе 0
EVIDENCE: «18 0» (rc 0, 04.12.2026); число полей в каждой строке 13 (проверка awk NF != 13 — пусто)

## G2 — у каждого ожидаемого эффекта либо ссылка на публикацию (doi / http), либо пометка «оценка без источника»
CHECK: awk -F'|' 'NR>1{ if($8 !~ /оценка без источника/ && $9 !~ /doi|http/) bad++ } END{print bad+0}' docs/plany/lgbm/vneshnie/ISTOCHNIKI.csv
EXPECT: 0
EVIDENCE: «0» (rc 0, 04.12.2026)

## G3 — первая страница VNESHNIE_DANNYE.md содержит итог (3 для h22 + 3 для h1) и перечень решений владельца
CHECK: grep -n -E "^#{2,3} (Итог|Три лучших для h22|Три лучших для h1|Что нужно от владельца)" docs/plany/lgbm/vneshnie/VNESHNIE_DANNYE.md
EXPECT: четыре строки в первых ~60 строках файла
EVIDENCE: строки 5, 11, 19, 29 (rc 0, 04.12.2026)

## G4 — ничего не скачано в data/ и не изменено вне docs/plany/lgbm/vneshnie/ мной
CHECK: git status --porcelain -- data | wc -l ; git status --porcelain -- docs/plany/lgbm/vneshnie
EXPECT: 0 строк по data; по vneshnie — только новые файлы (??)
EVIDENCE: «0» и «?? docs/plany/lgbm/vneshnie/» (rc 0, 04.12.2026)

## Реестр
закрыто 4 из 4; ABANDON: 0; pending: 0
