# GATES — Р5-RAS (расхождения п. 10 блока Ж-315, вопросы 1, 3–10)

Только чтение и документ. Выход: `RASHOZHDENIYA.md`, скрипты `scripts/`, таблицы `Q*.csv` рядом. Запись — только в `docs/otchety/gl3v/RASH/`.
Запуск (из корня репозитория): `python3 -W ignore docs/otchety/gl3v/RASH/scripts/<имя>.py`. Все девять запущены 28.11.2026 последним прогоном, rc 0.

G1 — Вопрос 1 (резерв h22 = LightGBM, не HAR-J)
CHECK: python3 -W ignore docs/otchety/gl3v/RASH/scripts/q01_reserve.py
EXPECT: М17 dev и full LightGBM T3c3.F3 и HAR-J T1-FULL-FINAL h22 совпали с FIX_h22.json; dev выбирает L, full — H; rc 0
EVIDENCE: rc 0; dev H 0,5363 / L 0,5265; full H 0,9137 / L 0,9280; «OK: по dev L лучше H, по full H лучше L»

G3 — Вопрос 3 (0,2809 против 0,2725)
CHECK: python3 -W ignore docs/otchety/gl3v/RASH/scripts/q03_h1_dev.py
EXPECT: М17 dev обоих рядов на одних 21454 ключах; T4.F.h1 ≡ T4.B0.h1 побитно; rc 0
EVIDENCE: rc 0; T4.F.h1 0,28091 = T4.B0.h1 (max |разность| 0,0); f_F C4K 0,27254; ключи совпали

G4 — Вопрос 4 (какой ряд «М17 старой модели»)
CHECK: python3 -W ignore docs/otchety/gl3v/RASH/scripts/q04_m17_ids.py
EXPECT: таблица (модель, h) -> id ряда; число SVOD совпало с пересчётом во всех 22 ячейках
EVIDENCE: rc 0; 22 из 22 совпали; Q04_M17_IDS.csv

G5 — Вопрос 5 (39 488 ключей)
CHECK: python3 -W ignore docs/otchety/gl3v/RASH/scripts/q05_keys.py
EXPECT: 17 бумаг, даты 2017-01-03…2025-12-30, t+ в 2026: 17 / 85 / 374; 39 471; 39 236
EVIDENCE: rc 0; «ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ»; Q05_KEYS_SOSTAV.csv, Q05_KEYS_YEAR.csv

G6 — Вопрос 6 (печать D1 против М17, 4 модели × 3 h)
CHECK: python3 -W ignore docs/otchety/gl3v/RASH/scripts/q06_print_vs_m17.py
EXPECT: 12 строк; D1 печатных рядов = печать там, где «совпало»; М17 ≈ D2
EVIDENCE: rc 0; Q06_PRINT_VS_M17.csv (12 строк)

G7 — Вопрос 7 (состав 17)
CHECK: python3 -W ignore docs/otchety/gl3v/RASH/scripts/q07_sostav.py
EXPECT: расчёты, код, п. 6.1, v5, v6 = архив; слайд 24, docx 2.1, v8 слайд 6 отличаются; rc 0
EVIDENCE: rc 0; Q07_SOSTAV_RASHOZHDENIYA.csv (24 бумаги), Q07_SOSTAV_SPISKI.csv (16 источников)

G8 — Вопрос 8 (LightGBM h5 0,821)
CHECK: python3 -W ignore docs/otchety/gl3v/RASH/scripts/q08_lgb_h5.py
EXPECT: 0,821 = среднее qlike_corrected = 0,504 × original; прогнозы дают 1,629 (dart) и 0,898 (gbdt)
EVIDENCE: rc 0; отношение 0,5039…0,5041; 1,6290 / 0,8980

G9 — Вопрос 9 (DM 3,41)
CHECK: python3 -W ignore docs/otchety/gl3v/RASH/scripts/q09_dm341.py
EXPECT: простое t: h1 13,55, h5 0,16, h22 7,03; ни одна гипотеза не даёт 3,41
EVIDENCE: rc 0; 13,553 / 0,160 / 7,034; ближайшая гипотеза 4,226 (×0,955)

G10 — Вопрос 10 (зависимость от определения RV)
CHECK: python3 -W ignore docs/otchety/gl3v/RASH/scripts/q10_rv_scale.py
EXPECT: М17 шкалы С 0,2998 и О 0,3690 на одних прогнозах; RMSE/MAE HAR-J h1 57,02/3,99; перечень выводов
EVIDENCE: rc 0; 0,2998 / 0,3690; 57,02 / 3,991; Q10_*.csv

G11 — документ
CHECK: файл RASH/RASHOZHDENIYA.md содержит разделы 1, 3–10 и итог «закрыто N из M»
EXPECT: 9 вопросов, у каждого ответ, числа с путём и командой, причина, что исправить и кому
EVIDENCE: разделы 1, 3–10 и сводка есть; «Закрыто 9 из 9 вопросов постановки»; причина не установлена по 9, частично по 7 и 8 — названо в документе
