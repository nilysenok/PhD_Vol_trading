# GATES — лист Р5-OTL (независимость отложенной проверки, Ж-315 п. 14, 28.11.2026 19:0x по `date`)

Работа — анализ метаданных и документ. Данные ≥ 2026-01-01 не открывались; исключение по (60) — счёт строк `T1-FULL-FINAL_h*.parquet` (только столбцы `date`, `t_plus`, печать чисел).

## G1. Перечень обращений к 2026 (цель янв.–фев. в М17 full, бары M10, буфер, `dre_fwd`/`fwd`/`fwd2`)
- CHECK: `grep -c "^| О[0-9]" docs/otchety/gl3v/OTL/NEZAVISIMOST.md`
- EXPECT: ≥ 8
- EVIDENCE: 10 — закрыт

## G2. Счёт строк М17 full с t⁺ в 2026 воспроизведён и не выходит за конец dev
- CHECK: `python3 scratchpad/count_tplus.py` (строки date ≤ 2025-12-31 и t⁺ ≥ 2026-01-01; t⁺ ≥ 2026-02-04)
- EXPECT: 17 / 85 / 374 при h = 1 / 5 / 22 (толкование (60)); строк с t⁺ ≥ 04.02: 0
- EVIDENCE: «h1 17 … h5 85 … h22 374»; «t+ >= 2026-02-04 среди date<=2025: 0» для всех трёх h — закрыт

## G3. Решения, которые могли видеть 2026, названы с датами и окнами
- CHECK: `grep -n "^## 2\." docs/otchety/gl3v/OTL/NEZAVISIMOST.md`, таблица содержит строки про гибрид (W1…AB), КЛ/ступени (70), цели ячеек
- EXPECT: раздел найден, ≥ 6 строк решений
- EVIDENCE: строка 29, 7 строк решений — закрыт

## G4. Перекрытия многодневных целей и минимальный буфер
- CHECK: `grep -n "Минимальный буфер по целям" docs/otchety/gl3v/OTL/NEZAVISIMOST.md`
- EXPECT: число сессий буфера и основание
- EVIDENCE: «0 сессий после 27.02», основание — конец архива M10 и конец full 03.02 — закрыт

## G5. Вывод по моделям и горизонтам (7 моделей × 3 h)
- CHECK: таблица §4 `NEZAVISIMOST.md`: строки HAR-J, XGBoost, LightGBM, GJR/LSTM/GRU, гибрид, столбцы h = 1, 5, 22
- EXPECT: все ячейки заполнены
- EVIDENCE: заполнены; гибрид — «Ч» по всем h — закрыт

## G6. Черновик v3: окно, буфер, состав, мощность
- CHECK: `grep -n "^## " docs/otchety/gl3v/OTL/PROTOKOL_OTLOZH_v3_chernovik.md`
- EXPECT: разделы окна/буфера, состава, мощности
- EVIDENCE: разд. 1 (окно и буфер), 2 (состав), 4 (мощность: 180 дат, ≈ 8 / 8 / 4 блока) — закрыт

## G7. Протокол v2 не изменён
- CHECK: `shasum -a 256 docs/otchety/gl3v/PROTOKOL_OTLOZH.md`
- EXPECT: 2785a0103ad37599defbf223fe315c0f357bb2c293e1f09d9fd7d3f8b04751c4 (до листа; mtime 28.11 12:20:16)
- EVIDENCE: совпадает — закрыт

## G8. Содержимое данных 2026 и запрещённых файлов не читалось
- CHECK: ручной гейт (команды недоступны): список прочитанного в шапке `NEZAVISIMOST.md`; `stat` по `data/fwd*`, `data/dre_fwd`; `.env`, `test_locked/`, `OPENED_*.json`, `AVAIL.csv`, `CHECKS.*` не открывались
- EXPECT: нет чтений сверх G2
- EVIDENCE: подтверждаю по ходу работы; доказательств по файловой системе нет (время доступа ненадёжно, §1 `NEZAVISIMOST.md`) — закрыт как ручной

## G9. Запись только в `OTL/`
- CHECK: `git status --short docs/otchety/gl3v/OTL docs/otchety/gl3v/PROTOKOL_OTLOZH.md`
- EXPECT: новые файлы только `OTL/NEZAVISIMOST.md`, `OTL/PROTOKOL_OTLOZH_v3_chernovik.md`, `OTL/GATES_R5.md`
- EVIDENCE: `?? OTL/NEZAVISIMOST.md`, `?? OTL/PROTOKOL_OTLOZH_v3_chernovik.md` (+ этот файл); прочее без изменений. Скрипт счёта — в scratchpad вне репозитория — закрыт

## Отступления
- Формы шелла: запрещённые не применялись; `python3 -I` не запустился (нет `pyarrow` в изолированном режиме) — запущен обычный `python3` на скрипте из scratchpad.
- История git по путям `data/fwd*`, `scripts/fwd`, `data/dre_fwd` пуста на ветке — даты взяты из журнала и `stat`.

Закрыто 9 из 9 (G8 — ручной).
