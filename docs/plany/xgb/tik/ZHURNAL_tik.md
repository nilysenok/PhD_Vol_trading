# Журнал листа Т-движок (XGBoost по тикерам), 04.12.2026

Время — по `date` (МСК). Карточка ступеней (`KARTOCHKA_STUPENEJ.md`, коммит 34de966bc) исполнена буквально; изменений нет.

## 14:19–14:50 · Проверка сдвига входов (Д1) — первая строка

- Снимок матрицы = источникам: расхождений признаков 0 из 234 (строки ≤ 2021, независимая сверка), цели y1, y5, y22 = RV дня t+h на 32 409 / 32 341 / 32 052 строках. Тесты «будущее не влияет» (снимок — `test_gl3v_xgbtik_snimok.py`, ячейка — `test_gl3v_xgbtik_cell.py`) зелёные: 6 и 8 passed.
- **`tests/test_pit_v3_leak.py` не запускается (красное):** `FileNotFoundError` на `…/.claude/worktrees/agent-a51b95b5ae61fb6bc/data/iss_check/rv_1850_noquar.parquet` — путь зашит в `scripts/analysis/m0_pit_lib.py:18`, каталог удалён уборкой 04.12. Файл v3 тот же по sha (`8c51bfa1…`), что тестировался 26.10 (`2026-10-26_features_v3.md`). Править `scripts/` не в моём владении; нужно решение дирижёра (восстановить `rv_1850_noquar.parquet` или поправить путь).

## Входы (sha256, `VHODY_SHA.csv`)

| Вход | sha256 |
|---|---|
| features_all.parquet | `e8ce91413d0a808dcd1465dca69aa678906d2b946d334bb107b6c742aa8f8262` |
| features_pit_v3.parquet | `8c51bfa1eb6ee8624f7e9e0759c693152402a4c76b9e438d69a8f542aadfe0bc` |
| config.json (234 имени) | `abc0b4d0c5e991cac4ba071092463f102c4a99319a3eee089eed2448a3350329` |
| matrica_234.parquet (снимок, 50 447 строк, 09.06.2014–30.12.2025; 31.12.2025 — не торговый день) | `2cc8acf8ee2159911b12652ad51f68ce0dcadb000f76ef05584860a2de9b954e` |
| SETKA.csv | `5b5567027134fcb9caf5a92e0e7c67b34bcca8caf2efe2f32119ab1f3919be9e` |

## Что запущено

- 14:37:23 · круг 1: `OMP_NUM_THREADS=1 nohup python3 -m models_v2.gl3v.xgbtik.run --stupen T3a,T1,T3b,T0 --workers 6 --threads 1 --pidfile data/regen/gl3v/XGBTIK/logs/krug1.pid > data/regen/gl3v/XGBTIK/logs/krug1.log` — **pid главного процесса 4595** (файл `logs/krug1.pid`), плюс 6 рабочих процессов (spawn). Раскладка 6 × 1 поток (замер: 6 ячеек h5 якоря 2021 — 138 с при 6×1 против 248 с при 3×2).
- Прогресс — `data/regen/gl3v/XGBTIK/PROGRESS.txt`, ошибки — строки `ОШИБКА` в `logs/krug1.log` (на 14:50 — 0).
- 14:50 · Т3а готова целиком (459 ячеек за ≈ 12,5 мин); идёт Т1.
- Первая оценка dev (Т3а, якоря 2017–2021): `python3 -m models_v2.gl3v.xgbtik.ocenka --okno dev --stupen T3a` → `docs/plany/xgb/tik/OCENKA_dev.csv` (строка 2019 в окне dev не выдаётся; перезапись файла при следующей ступени — запускать с нужным `--stupen`).

## Оценка времени (грубая; PROGRESS.txt пересчитывает по факту)

Ячейка Т1: SBER h5 якорь 2017 — 34 с; якорь 2021 — 99–136 с (при 6 параллельных, нагрузка машины 5–23). Оценка конца: Т1 ≈ 17:20, Т3б ≈ 18:45, Т0 ≈ 21:45 (Т0 — общая модель на 17-кратной выборке, 27 ячеек; оценка Т0 — наименее надёжная). Dev-якоря (2017–2021) каждой ступени готовы раньше: Т1 ≈ 16:00.

## Решения класса B (умолчания, отменяются словом владельца)

1. Отбор параметров для Т3а/Т3б/Т4 — по QLIKE валидации прогноза exp(ŷ) («форма ступени» = форма Т1); обе поправки считаются из сохранённых s².
2. s²-обуч / s²-вал — дисперсия с ddof = 1 (Д7), строки rv ≤ 0 исключены (ln не определён); в обучении строки rv ≤ 0 остаются как в проекте (ln(RV + 1e-10)).
3. «Дата прогноза» = день t строки; последние h строк 2025 года без цели (цель в 2026 — вне допустимых данных) в прогноз не входят. Оценка dev — по t⁺ ≤ 31.12.2021.
4. Прогноз ŷ хранится в float32 (родной тип XGBoost); `rv` хранится отдельным столбцом (точное значение, не exp(y)).
5. IRAO — как есть (толкование 4 X-009); в таблицах оценки — строка `M16_bez_IRAO`.

## Отступления

- Тест `test_pit_v3_leak.py` не выполнен — см. первую строку (не по вине листа).
- Проба раскладки на 6 ячейках якоря 2021 (T1, h5) вместо одной; ячейки пробы удалены, после чего посчитаны в круге заново.

- 04.12 15:05 · `tests/test_gl3v_xgbtik_vybor.py` (12 тестов, 6 мутантов): закрыты V1, V2, V3, V7, V9, V11 из VERIFY_TIK п. 6; боевой код не менялся; все `test_gl3v_xgbtik_*.py` при OMP_NUM_THREADS=1: 56 passed, 5.9 с.
- 04.12 · Лист Т-отчёт: генератор отчёта круга `models_v2/gl3v/xgbtik/otchet_{metrika,vybor,popytki,tablicy,md,run}.py` (новые файлы; `cell/windows/consts/grid` — ключ кэша — и `store/run/ocenka` не тронуты). Команды: `python3 -m models_v2.gl3v.xgbtik.otchet_run --otkryt --stupeni T1,T3a --krug N --da "<решение с датой>"` (только по команде владельца), `--check --krug N`, `--suhoj --stupeni T3a`. full и 2019 на реальных данных не открывались; `--suhoj T3a`: 459 из 459, М17 dev совпал с OCENKA_dev.csv. Тесты `tests/test_gl3v_xgbtik_otchet_*.py` + прежние: 90 passed.
  Решения класса B: разделитель CSV круга «;», числа с запятой; ранг среднего ранга — среди попадающих по всем шести; Т0 — справка, не кандидат; в POPYTKI.csv добавлена графа `reshenie_vladeltsa`; отчёт круга N строится по всем парам POPYTKI с кругом ≤ N; `--check` читает full открытых ступеней, но ничего не пишет и повторным просмотром не считается; dev М17 (как в OCENKA_dev.csv) содержит наблюдения 2019 года.
- 04.12 16:20 · Лист Т-ступени-3 (карточка, запись 16:08). Новые модули `st3_{stages,cell,run,forms,ocenka,otchet,queue}.py`; ключ кэша прежних ступеней и `st2_*` не тронуты (окно W уже было в `cell/windows`, ступени вносятся в `consts.STAGES` только в процессе). Ступени: T4a_W, T4b_W, T4_W (своя настройка K = 8) и T6_4a_W, T6_4b_W, T6_4_W (общий выбор по кривым ступени с тем же W, модели с окном W), W = 2, 3, 4. Т2п = exp(ŷ + s²-обуч/4): формула в `ocenka.form_frames`; `otchet_metrika.evaluate` берёт формы ступени из POPYTKI.csv (круг ≤ N).
  Запуск 16:17: `st3_run --stupen T4a_2,T4a_3,T4a_4,T6_4a_2,T6_4a_3,T6_4a_4 --workers 2 --threads 1` — pid в `logs/st3.pid`, лог `logs/st3.log`, прогресс `PROGRESS_st3.txt`; очередь `st3_queue` (pid `logs/st3_queue.pid`, лог `logs/st3_queue.log`) ждёт pid из `st2.pid`, `krug1.pid`, затем `st2_run --stupen T6b,T6v --workers 4`, затем `st3_run` T4b_* → T6_4b_* → T4_* → T6_4_* на 6 процессах (прогресс `PROGRESS_st3_ochered.txt`).
  Единые команды: dev — `python3 -m models_v2.gl3v.xgbtik.st3_ocenka [--stupen …]` → `OCENKA_dev_4formy.csv`; отчёт/открытие — `python3 -m models_v2.gl3v.xgbtik.st3_otchet --otkryt --stupeni … --krug N --da "…"` (только по команде владельца).
  Решения класса B: формы по умолчанию в `ocenka.FORMS` остались тремя (прежние тесты зависят), четвёртая включается `st3_forms.enable()` в единых командах; имена ступеней T4_W (с подчёркиванием, не T4-W из `consts.STAGES`); Т6_4х_W — общий выбор по среднему QLIKE 17 бумаг (правило листа 2), s²-вал — модель настройки в окне W; якоря 2022–2025 считаются (как у прежних ступеней), их QLIKE не читался и не печатался; `--progress` у `st3_run` — отдельный файл у очереди.
- 04.12 17:13 · Лист Т-ступени-4 (карточка, запись 17:08, Т9 «опорный уровень»). Новые модули `st4_{stages,cell,run,ocenka,otchet}.py`; прежние файлы (в т. ч. ключ кэша идущих прогонов) не тронуты (`git status`: только `??`). Ступени: T9{d,n,m}_{a,b,v} (своя настройка K = 8) и T6_9{d,n,m}_{a,b,v} (общий выбор), суффикс a/b/v = 23/122/234 признака. base_margin = ln(x_t), base_score = 0, ŷ = маржа + деревья; кривая валидации — с маржой валидационных строк; замена при x ≤ 0 / пропуске / inf: rv_d → rv_w → rv_m → среднее ln RV обучающей части той модели, что прогнозирует (настройка — её обучение, итог — итоговое).
  Запуск 17:11: `st4_run --stupen T9n_a,T9d_a,T9m_a,T6_9n_a,T6_9d_a,T6_9m_a --workers 3 --threads 1`, pid в `logs/st4.pid`, лог `logs/st4.log`, прогресс `PROGRESS_st4.txt`. Единые команды: dev — `python3 -m models_v2.gl3v.xgbtik.st4_ocenka [--stupen …]` → `OCENKA_dev_4formy.csv`; отчёт/открытие — `python3 -m models_v2.gl3v.xgbtik.st4_otchet --otkryt --stupeni … --krug N --da "…"` (только по команде владельца); наборы 122 и 234 — `OMP_NUM_THREADS=1 nohup python3 -m models_v2.gl3v.xgbtik.st4_run --nabor b --opory n,d,m --workers 3 --threads 1 --pidfile data/regen/gl3v/XGBTIK/logs/st4b.pid --progress PROGRESS_st4b.txt` (для 234 — `--nabor v`).
  Решения класса B: цепочка замены для Т9н начинается с rv_w, для Т9м — с rv_m (по списку карточки); в meta ячейки — `bm_mean_final`, `y_mean_final`, `share_replaced_final`, `fallback_final`; шкала проверена (G26): rv_d/rv_w/rv_m — дневная RV, как цель. Замечание: rv_d на день t = RV дня t−1 (признак лагирован на сутки).
- 04.12 16:07 · Лист Т-ступени-2. Новые модули `st2_{stages,cell,run,ocenka,otchet}.py` (ключ кэша прежних ступеней не тронут). Запуск: `st2_run --stupen T7,T6a,T7_6,T5a,T6_5a --workers 4`, pid в `logs/st2.pid`, лог `logs/st2.log`, прогресс `PROGRESS_st2.txt`. Посчитаны Т7, Т6а, Т7-6 (по 459 ячеек), идут Т5а, Т6-5а.
  Решения класса B: ступени названы T5a, T6a, T6b, T6v, T7, T7_6, T6_5a (имена каталогов ячеек); «середина диапазонов» — глубина 6 (5,5 округлена как середина страты LHS), остальное — полусумма границ; общий выбор — равные веса бумаг, ничья → меньшая точка, меньшее n; s²-вал в Т6 — модель настройки переобучена с общей точкой (кривые прогнозов не хранятся); якоря 2022–2025 считаются (как у прежних ступеней), в отчёты не выводятся; dev-оценка — `st2_ocenka` → `OCENKA_dev_st2.csv` (прежний `OCENKA_dev.csv` не перезаписывается).
- 04.12 18:00 · Лист Т-ступени-5 (карточка, запись 17:50: Т10, Т5б/Т6-5б). Новые модули `st5_{stages,cell,run,queue,ocenka,otchet}.py` (прежние файлы, в т. ч. ключ кэша идущих прогонов, не тронуты: `git status models_v2 tests` — только `??`). Ступени: T10_a/b/v (усреднение зёрен 42–46 в точке источника T6_5a/b/v), T5b/T5v (сетка Т5, 122/234), T6_5b/T6_5v (общий выбор). T5b/T6_5b считаются кодом st2_cell: имена вносятся в `st2_stages.ST2` только в процессе (`st5_stages.inject`), ключ — `st2_stages.key` (тот, что дал бы st2_run).
  Т10: точка (сетка, n) читается из 17 ячеек T6_5a пары (h, Y), не совпадают у бумаг или с сеткой — ошибка; 5 итоговых моделей и 5 моделей «без валидационного года» (строки обучения = `windows.split`, как у итоговой T6_5a); ŷ = среднее ŷ зёрен (лог-шкала, float32), s²-обуч и s²-вал (ddof = 1) — по среднему прогнозу; ŷ каждого зерна — столбцы `yhat_42…yhat_46`. Зерно 42 сверяется с ŷ ячейки источника побитно при каждом расчёте (`seed42_equals_source` в мета) — **проверено на реальной ячейке SBER h5 2017 (точка 32, n 500): `np.array_equal` = True** (`tests/test_gl3v_xgbtik_st5_real.py`).
  Запуск 17:53: `st5_run --nabor a --workers 3 --threads 1` — T10_a 459 из 459 за ≈ 4 мин, ошибок 0 (pid `logs/st5.pid`, лог `logs/st5.log`, `PROGRESS_st5.txt`). dev М17 (exp): h1 0,3018 (T6_5a 0,3020), h5 0,4445 (0,4463), h22 0,6565 (0,6590).
  Очередь `st5_queue` (pid `logs/st5_queue.pid`, лог `logs/st5_queue.log`): ждёт pid из `krug1.pid` и `st5.pid`, затем `st5_run --nabor b --workers 5 --threads 1 --progress PROGRESS_st5_ochered.txt` (T5b → T6_5b → T10_b). Набор 234 (запустить позже): `OMP_NUM_THREADS=1 nohup python3 -m models_v2.gl3v.xgbtik.st5_run --nabor v --workers 5 --threads 1 --pidfile data/regen/gl3v/XGBTIK/logs/st5v.pid --progress PROGRESS_st5v.txt > data/regen/gl3v/XGBTIK/logs/st5v.log 2>&1 &`.
  Единые команды (видят все ступени, четыре формы): `python3 -m models_v2.gl3v.xgbtik.st5_ocenka [--stupen …]` (без `--stupen` перезаписывает `OCENKA_dev_4formy.csv` по всем готовым ступеням; с `--stupen` — только по названным), `python3 -m models_v2.gl3v.xgbtik.st5_otchet --suhoj|--check|--otkryt …` (открытие — только по команде владельца).
  Решения класса B: очередь ждёт и `st5.pid` (мои процессы не складываются свыше 5); Т10 — отдельные ступени-кэш, не пересчёт T6_5a; ранний `st5_ocenka --stupen T6_5a,T10_a` на минуту сократил `OCENKA_dev_4formy.csv` до двух ступеней — файл тут же пересобран командой по умолчанию (все готовые ступени; в нём теперь и T10_a). Тесты `test_gl3v_xgbtik_st5_seeds.py` (12, мутантов 12: среднее exp, 4 зерна, одно зерно ×5, s² по одному зерну (обуч/вал), вал-модели с валидационным годом, точка выбрана заново, одна бумага, без проверки согласия) и `…_st5_real.py` (2); все `test_gl3v_xgbtik_*.py`, OMP_NUM_THREADS=1: 181 passed, 79 с. full/2019 не открывались, QLIKE дат после 2021 не считался.
