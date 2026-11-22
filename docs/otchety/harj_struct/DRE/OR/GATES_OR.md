# GATES_OR — границы достижимого качества W9 / DRe / RG-e (раздел OR пакета Ж-306), автор `kodir`, 22.11.2026

Задание: `docs/zadaniya/2026-11-22_granicy_blok.md` (блок Ж-306 и пакет, раздел OR). Владение: `models_v2/s18/dre_orc*.py`, `docs/otchety/harj_struct/DRE/OR/`. Тесты пишет другой агент. Запуск из корня: `python3 -W ignore -m models_v2.s18.dre_orc <--write|--check>`.
Scratchpad `SCR` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/orc` (syn.py, verify.py, tie_mut.py, rewrite_refuse.py, snap.py).
Годы и «2022 год» — по году t⁺ (как годы W15). Обе идеальные строки — «расчёт задним числом (по фактической RV), не правило». В CSV числа записаны с 12 значащими цифрами (`%.12g`): независимая сверка с CSV — до этой точности (1e-11 относительно).

## G1 — код ≤ 400 строк, компилируется
CHECK: wc -l models_v2/s18/dre_orc*.py; python3 -m py_compile models_v2/s18/dre_orc*.py
EXPECT: сумма ≤ 400 (каждая функция ≤ 40 или помечена); rc 0
EVIDENCE: 22.11 — dre_orc 245, dre_orc_md 89 (всего 334); py_compile rc=0; единственная длинная функция `compute` помечена `# xtask: длинная`. Закрыт.

## G2 — сверка Q: W9, DRe, RG-e, K2, K3 с RG_MAIN.csv до 12 значащих цифр; sha RG-e.parquet = шапке RG_MAIN.csv; RG-e.parquet = `drg_rule.build` побитно
CHECK: python3 -W ignore -m models_v2.s18.dre_orc --check (сверка внутри compute); python3 -W ignore SCR/tie_mut.py (подмена на 1e-6 → SystemExit)
EXPECT: 0 расхождений; подмена — отказ до записи
EVIDENCE: 22.11 — `--check` rc=0; сверки: Q RG-e 0.208740536403, DRe 0.209527780726, W9 0.211397999293, K2 0.218812255065, K3 0.219519591779 — совпали; sha RG-e = f841590b… = шапка RG_MAIN. tie_mut.py: без подмены прошла; подмена Q каждого из пяти рядов на 1e-6 — пять отказов SystemExit; подмена порога OSNOVA на 1e-9 — отказ; `OK`, rc=0. Закрыт.

## G3 — пороги Q_thr(3, 4, 5) из полной точности = OSNOVA.md разд. 2 (0,204812411540 / 0,202617215622 / 0,200422019704) до 1e-12
CHECK: --check; python3 -W ignore SCR/verify.py (независимый счёт на `math`)
EXPECT: |разность| ≤ 1e-12 по трём порогам
EVIDENCE: 22.11 — verify.py: «G3 пороги: макс. разность 4.41e-13»; в коде допуск 1e-12 (`thresholds`), отказ при превышении проверен tie_mut.py. Закрыт.

## G4 — на датах W9 = DRe обе границы побитно равны l_W9; число таких дат напечатано
CHECK: --check; python3 -W ignore SCR/syn.py
EXPECT: расхождений 0
EVIDENCE: 22.11 — «на 649 датах W9 = DRe обе границы побитно равны l_W9» (проверка внутри compute, view int64; отказ SystemExit); syn.py: ничья на синтетике побитно. Закрыт.

## G5 — z_t = l_RG − l_X ≥ 0 для OR-c и OR-i на всех 2198 датах; l_i ≤ l_c ≤ min(l_W9, l_DRe)
CHECK: --check; python3 -W ignore SCR/verify.py
EXPECT: min z ≥ 0; нарушений порядка 0
EVIDENCE: 22.11 — «z_t ≥ 0 на всех 2198 датах у обеих границ; l_i ≤ l_c ≤ min(l_W9, l_DRe)» (внутри compute, отказ при нарушении); verify.py пересчитал z независимо (assert zz.min() ≥ 0). Закрыт.

## G6 — известный ответ на синтетике: RV внутри интервала → потеря 0; RV вне → потеря ближней границы; выбор → меньшая из двух; плохая RV/прогноз — отказ; мутант «clip без нижней границы» отличим
CHECK: python3 -W ignore SCR/syn.py
EXPECT: OK, rc 0
EVIDENCE: 22.11 — `OK`, rc=0 (6 дат с ожидаемыми значениями по ручной формуле, RV = 0, NaN, −1 и NaN в прогнозе — SystemExit). Закрыт.

## G7 — OR_TABLE.csv: 5 строк (W9, DRe, RG-e, OR-c, OR-i); Q, A_K2, A_K3, расстояния до +3 и +5 (QLIKE и п.п.); подпись у OR-c, OR-i
CHECK: python3 -W ignore SCR/verify.py (независимый счёт A, расстояний), подпись в колонке note
EXPECT: совпало до точности CSV (12 знач. цифр); подпись есть в обеих идеальных строках, у остальных пусто
EVIDENCE: 22.11 — «G7 таблица: макс. разность 4.86e-12; подписи есть» (разность — округление %.12g). Закрыт.

## G8 — OR_ZAPAS.csv: доля нужного запаса для +3 и +5 = (Q_RG − Q_thr)/(Q_RG − Q_X); разложение запаса: годы, 2022, 22 даты с наибольшим z; Σ по годам = полный запас
CHECK: python3 -W ignore SCR/verify.py
EXPECT: совпало до точности CSV; тождество Σ годов = всё
EVIDENCE: 22.11 — «G8/G9 запас, годы, 2022, top22, дни: макс. разность 1.61e-12»; доля для +3: OR-c 0,5387, OR-i 0,5374; для +5: 1,1408 / 1,1381; 2022 год: 12,09 % / 12,07 % запаса; 22 даты: 21,03 % / 20,98 %. Закрыт.

## G9 — OR_DAYS.csv: 22 строки OR-i и 22 строки OR-c с d, t⁺, RV, W9, DRe, RG-e, l, z, режим RG, знак a и признаки a–h (`dre_dx_feat.features`, только импорт)
CHECK: python3 -W ignore SCR/verify.py (число строк, d, t⁺ по argsort z, признаки = пересчёт features)
EXPECT: 44 строки; признаки совпали
EVIDENCE: 22.11 — «строк OR_DAYS 44»; «G9 признаки совпали с features на 44 строках»; d < t⁺ на всех строках. (Найдено и исправлено до закрытия: признак d перезаписывал колонку d — теперь колонки признаков `ft_a…ft_h`.) Закрыт.

## G10 — `--write`: отказ до записи; повторная запись иным содержимым — отказ; `--check` rc 0 и ничего не меняет (снимок)
CHECK: python3 -W ignore -m models_v2.s18.dre_orc --write; python3 -W ignore SCR/rewrite_refuse.py; python3 -W ignore SCR/snap.py
EXPECT: rc 0; отказ при подмене; снимок до == после
EVIDENCE: 22.11 — `--write` rc=0, четыре файла в `OR/`; rewrite_refuse.py (вывод — scratchpad): повторная запись тем же — no-op, иным — «файл уже есть с иным содержимым: OR_TABLE.csv — отказ до записи», файлы не изменились, `--check` видит подмену; snap.py: `--check` rc=0, «снимок до == после: True (9044 файлов)» (docs/otchety/harj_struct, harj_x1, data/regen/harj_struct). Закрыт.

## G11 — отчёт из таблиц: числа не вписаны руками; «Вывод» механический; обе идеальные строки подписаны
CHECK: --check (отчёт = пересчёту); python3 -W ignore SCR/verify.py (числа таблиц OR_TABLE/OR_ZAPAS найдены в отчёте в формате n())
EXPECT: расхождений 0; подпись ≥ 4 раз
EVIDENCE: 22.11 — «G11 числа таблиц есть в отчёте; всего чисел в отчёте 257»; `--check` rc=0; «Вывод» строится из `share_need` (≤ 1 / > 1) функцией `_verdict`. Доли признаков по всем 2198 датам в разд. 5 пересчитаны из `features` в коде, а не из CSV (в таблицы не входят). Закрыт.

## G12 — CHECKPOINT.json и ALL_TRIALS.csv, данные `data/*` не тронуты
CHECK: sha256sum CHECKPOINT.json ALL_TRIALS.csv до/после; SCR/snap.py
EXPECT: равны
EVIDENCE: 22.11 — sha до и после `--write`, `--check` равны (diff с ck_before.txt пуст); snap.py: данные не изменены. Закрыт.

Закрыто 12 из 12.
