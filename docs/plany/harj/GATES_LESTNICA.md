# Гейты карточки «Лестница HAR-J снизу» (до счёта)

Лист: карточка `docs/plany/harj/LESTNICA_SNIZU.md`, 04.12.2026. Каталог для всех команд — корень копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj`. Проверочный скрипт `/tmp/harj_lest_check.py` только читает карточку: разбирает блок `csv lestnica` из приложения и таблицы. Скрипт временный и в ветку не входит. Если его нет, его текст восстанавливается по описанию полей в приложении карточки.

## G1. Карточка есть и содержит обе лестницы
- CHECK: `python3 /tmp/harj_lest_check.py docs/plany/harj/LESTNICA_SNIZU.md G1`
- EXPECT: `h1 8 h5 8 tables True bottom_same True`. Восемь ступеней на каждом h. Есть таблицы 2.1 и 2.2. Нижние ступени 1а–1в на h1 и h5 совпадают по спецификации.
- EVIDENCE: `h1 8 h5 8 tables True bottom_same True`, rc 0 (04.12 ~11:05).

## G2. У каждой ступени ровно одно изменение
- CHECK: `python3 /tmp/harj_lest_check.py docs/plany/harj/LESTNICA_SNIZU.md G2`
- EXPECT:
  - соседние ступени различаются ровно одним полем из (форма, калибровка, свободный член, k, скачки, w + m): все разности = 1;
  - число параметров = наклоны + скачки + свободные члены + калибровка (`params_ok True`);
  - k ≤ 2 у всех ступеней.
- EVIDENCE: `h1 diffs [1, 1, 1, 1, 1, 1, 1] params_ok True k_le_2 True; h5 diffs [1, 1, 1, 1, 1, 1, 1] params_ok True k_le_2 True`, rc 0.

## G3. Ожидания записаны
- CHECK: `python3 /tmp/harj_lest_check.py docs/plany/harj/LESTNICA_SNIZU.md G3`
- EXPECT:
  - 16 строк, пустых ожиданий нет (`bad []`);
  - каждое ожидание — либо «оценка <диапазон>», либо «записано <число из файла>»;
  - в таблицах 2.1 и 2.2 у каждой из 16 ступеней ячейка ожидания помечена **оценка** или **… записано** (не меньше 16 таких меток).
- EVIDENCE: `rows 16 bad [] оценка 12 записано 4 table_cells 18`, rc 0. В число 18 входят две метки **оценка** в столбце «Ряд» и в разделе 3.

## G4. Ни одного нового числа full и ни одного расчёта
- CHECK:
  - `find data/regen docs/otchety -type f -newermt "2026-12-04 10:58" | wc -l`
  - `git status --short --untracked-files=no | wc -l`
  - `git diff --quiet -- docs/otchety/gl3v/REESTR.csv && echo REESTR unchanged`
- EXPECT:
  - `0`: нет новых рядов и таблиц после начала работы над карточкой;
  - `0`: отслеживаемые файлы не менялись;
  - `REESTR unchanged`: регистраций и счёта не было.
- EVIDENCE: `0`; `0`; `REESTR unchanged` (04.12 ~11:05). Неотслеживаемые `docs/plany/harj/H22/` и `models_v2/gl3v/harj22/` — не этого листа: это линия h22 соседнего агента, их не трогал.
- Ручная часть, командой не выражается: все числа М17 в карточке прочитаны из `FIX_h1.json`, `FIX_h5.json`, `T1/S3`, `T1/S4`, `T1/S5`, `T1/C10`, `HJ5/cikly`, `HJ5/rezultat`; обучений и прогнозов не запускалось.

## G5. Ряды, названные в карточке «готов», существуют
- CHECK: `cd data/regen/gl3v && for f in T1/T1s4.R1.KL0.dev.h1.parquet T1/T1s4.R1.KL1.full.h1.parquet T1/T1s5.K1.KL0.dev.h1.parquet T1/T1s5.K1.KL0.full.h1.parquet T1/T1-FULL-FINAL_h1.parquet KAL/KAL.HARJ.KL1.dev.h1.parquet KAL/KAL.HARJ.KL1.full.h1.parquet T1/T1c10.E1.KL1.dev.h5.parquet T1/T1c10.E1.KL1.full.h5.parquet; do test -f $f && echo ok || echo MISSING; done | sort | uniq -c`
- EXPECT: `9 ok`
- EVIDENCE: `9 ok`

Реестр: закрыто 5 из 5. Карточка написана до счёта; вопросы В1–В3 владельцу открыты, каждый с умолчанием. Это не гейты листа, но до их решения отчёт о лестнице — «передача», а не «готово».
