# GATES — лист В19-SV22 (свежий взгляд на h22, 05.12.2026)

Рабочий каталог: docs/plany/lgbm/gipotezy_h22_r12/. Все команды — из корня копии /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm.

## G1 — карта испробованного покрывает все каталоги наборов h22
CHECK: `cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm && n1=$(ls -d docs/plany/lgbm/gipotezy_h22 docs/plany/lgbm/gipotezy_h22_r* | grep -v r12 | wc -l | tr -d ' '); n2=$(grep -c '^| ИСТ ' docs/plany/lgbm/gipotezy_h22_r12/KARTA.md); echo "$n1 $n2"; for d in $(ls -d docs/plany/lgbm/gipotezy_h22 docs/plany/lgbm/gipotezy_h22_r* | grep -v r12); do b=$(basename $d); grep -q "^| ИСТ $b |" docs/plany/lgbm/gipotezy_h22_r12/KARTA.md || echo "MISS $b"; done`
EXPECT: два одинаковых числа (11 11), строк MISS нет
EVIDENCE: 05.12.2026 ~15:15 — вывод `11 11`, строк MISS нет, код 0. (Первый прогон дал `11 12`: заголовок таблицы начинался с «| ИСТ |»; столбец переименован в «метка», затем прогон повторён.)

## G2 — не меньше пяти карточек H22-70…
CHECK: `cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm && ls docs/plany/lgbm/gipotezy_h22_r12/H22-7*.md | wc -l`
EXPECT: ≥ 5
EVIDENCE: 05.12.2026 ~15:15 — вывод `5` (H22-70…H22-74), код 0.

## G3 — диагностика одной командой, только t⁺ ≤ 31.12.2021 (отказ в коде)
CHECK: `cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm && python3 docs/plany/lgbm/gipotezy_h22_r12/diag/sv22_diag.py`
EXPECT: код 0; последняя строка `OK max_tplus=<дата ≤ 2021-12-31>`; таблицы в diag/*.csv
EVIDENCE: 05.12.2026 ~15:14 — код 0; последняя строка `OK max_tplus=2021-12-30`; 15 таблиц в diag/ (A1, A2, A2b, A3, B1, B2, B3, C1, C1b, C2, C2b, D1, E1, E2, READ_FILES_SV22).

## G4 — в файлах листа нет чисел full
CHECK: `cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm && grep -rniE '0[,.]8638|0[,.]850|full[^ ]* *[=:] *0[,.][0-9]{3}|20(22|23|24|25)-[0-9]{2}-[0-9]{2}' docs/plany/lgbm/gipotezy_h22_r12/ --include='*.md' --include='*.csv' --include='*.py' | grep -v GATES.md | grep -viE 'задач|цель|BLOK' ; echo "exit=$?"`
EXPECT: строк совпадений нет (кроме цитаты цели владельца, отфильтрованной), `exit=1`
EVIDENCE: 05.12.2026 ~15:15 (после записи отчёта) — строк нет, вывод `exit=1`.
