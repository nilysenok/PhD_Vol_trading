# GATES: лист Т-движок (XGBoost по тикерам), 04.12.2026

Рабочая копия `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb`, ветка `gl3-v-xgb`. Время — по `date` (МСК). Правила — `KARTOCHKA_STUPENEJ.md` (не менялась).

## Сводка: закрыто 11 из 14; G9 красный (тест не запускается), G13–G14 идут (pid в `ZHURNAL_tik.md`)

### G1. Снимок матрицы: 234 признака, строки ≤ 31.12.2025, sha в VHODY_SHA.csv
CHECK: `python3 -m models_v2.gl3v.xgbtik.snimok && cat docs/plany/xgb/tik/VHODY_SHA.csv`
EXPECT: 50 447 строк, последняя дата ≤ 2025-12-31, sha источников = известным из KARTA_TIK.md п. 1 (8c51bf…, e8ce91…, abc0b4…)
EVIDENCE: `50447 2025-12-30 2cc8acf8…b954e`; в VHODY_SHA.csv `features_pit_v3 8c51bfa1…e0bc`, `features_all e8ce9141…8f8262`, `config_234 abc0b4d0…350329`, `matrica_234 2cc8acf8…`, `SETKA 5b556702…`. ЗАКРЫТ

### G2. Снимок = источники (независимая сверка, строки ≤ 2021) и цели = RV дня t+h
CHECK: `python3 <scratchpad>/check_snimok.py` (читает источники с фильтром даты ≤ 2021-12-31)
EXPECT: расхождений признаков 0 из 234; цели h1, h5, h22 совпадают
EVIDENCE: `столбцов в снимке: 234 расхождений признаков: 0 []`; `h1 … True` (32 409 строк), `h5 … True` (32 341), `h22 … True` (32 052). ЗАКРЫТ

### G3. SETKA.csv: 8 точек LHS, зерно 2811, диапазоны таблицы 2.6, sha в VHODY_SHA.csv
CHECK: `python3 -m pytest tests/test_gl3v_xgbtik_grid.py -q`
EXPECT: все тесты зелёные (диапазоны выписаны в тесте независимо от кода; по одной точке в каждой из 8 страт; мутанты пойманы)
EVIDENCE: `6 passed`. sha SETKA `5b5567027134fcb9caf5a92e0e7c67b34bcca8caf2efe2f32119ab1f3919be9e`. ЗАКРЫТ

### G4. Окна: валидационный год не в обучении; t⁺ прогнозного года не в обучении; окно Т4 ≤ W лет
CHECK: `python3 -m pytest tests/test_gl3v_xgbtik_windows.py -q`
EXPECT: известный ответ перебором + 4 мутанта пойманы
EVIDENCE: `5 passed`. ЗАКРЫТ

### G5. Ячейка: чужая бумага не в обучении; будущее не влияет; s²(Т2а) и s²(Т2б) не перепутаны; параметр вне диапазона отвергается
CHECK: `python3 -m pytest tests/test_gl3v_xgbtik_cell.py -q`
EXPECT: известные ответы + 4 мутанта пойманы (foreign ticker, t⁺ в году Y, swap s², проверка диапазона выключена)
EVIDENCE: `8 passed`. ЗАКРЫТ

### G6. Снимок: признак не сдвинут в будущее, строки после отсечки не материализуются, ±inf → NaN
CHECK: `python3 -m pytest tests/test_gl3v_xgbtik_snimok.py -q`
EXPECT: известный ответ + «будущее не влияет» + 4 мутанта пойманы
EVIDENCE: `6 passed`. ЗАКРЫТ

### G7. Ключ кэша: подмена любого входа при том же ключе — промах; порядок задач; наборы признаков 23/122/234
CHECK: `python3 -m pytest tests/test_gl3v_xgbtik_store.py -q`
EXPECT: ключ зависит от sha матрицы, сетки, кода, параметров ступени, бумаги, h, года; мутанты пойманы
EVIDENCE: `11 passed`. ЗАКРЫТ

### G8. Оценка dev: М17, D1, по бумагам, по годам; физически не читает строки вне окна; 2019 не выдаётся
CHECK: `python3 -m pytest tests/test_gl3v_xgbtik_ocenka.py -q`
EXPECT: известный ответ перебором; файлы якорей ≥ 2022 не открываются; фильтр t⁺ ≤ 31.12.2021 при чтении; 4 мутанта пойманы
EVIDENCE: `8 passed`. ЗАКРЫТ

### G9. Тест `tests/test_pit_v3_leak.py` (сборка features_pit_v3 не заглядывает вперёд)
CHECK: `python3 tests/test_pit_v3_leak.py`
EXPECT: код выхода 0
EVIDENCE: rc=1, `FileNotFoundError … /Desktop/Старое/PhD_Vol_trading/.claude/worktrees/agent-a51b95b5ae61fb6bc/data/iss_check/rv_1850_noquar.parquet` (путь зашит в `scripts/analysis/m0_pit_lib.py:18`, каталог worktree удалён уборкой 04.12). НЕ ЗАКРЫТ: тест не запускается, не по вине листа; `pytest tests/test_pit_v3_leak.py` собирает 0 тестов (это скрипт). Замена в рамках листа — тест «будущее не влияет» на снимке (G6) и сверка G2; сам файл PIT v3 тот же по sha (G1)

### G10. Код: файлы ≤ 500 строк, компиляция
CHECK: `python3 -m py_compile models_v2/gl3v/xgbtik/*.py tests/test_gl3v_xgbtik_*.py && wc -l models_v2/gl3v/xgbtik/*.py tests/test_gl3v_xgbtik_*.py`
EXPECT: rc 0; максимум < 200 строк
EVIDENCE: см. ZHURNAL_tik.md (итог проверок); наибольший файл `ocenka.py` 125 строк. ЗАКРЫТ

### G11. Проба: одна ячейка SBER h5 2017 Т1, раскладка процессов
CHECK: `python3 -m models_v2.gl3v.xgbtik.run --stupen T1 --tiker SBER --h 5 --yakor 2017 --workers 1 --threads 1`
EXPECT: ячейка посчитана; 6 процессов × 1 поток быстрее, чем 3 × 2
EVIDENCE: 34 с (якорь 2017). 6 ячеек h5 якоря 2021: 6×1 — 138 с на все шесть, 3×2 — 248 с. Выбрано 6 × 1. ЗАКРЫТ

### G12. Оценка `--okno dev` на реальных ячейках запускается
CHECK: `python3 -m models_v2.gl3v.xgbtik.ocenka --okno dev --stupen T3a` после готовности якорей 2017–2021 ступени T3a
EXPECT: таблица М17/D1 по формам; без строки 2019
EVIDENCE: 14:43 `окно dev: записано 216 строк в docs/plany/xgb/tik/OCENKA_dev.csv`; выданы M17, M16_bez_IRAO, D1 по формам exp/T2a/T2b для h1, h5, h22; метрик `god_2019` в файле 0, годы `god_2017 god_2018 god_2020 god_2021`. ЗАКРЫТ

### G13. Запуск круга 1 в фоне (T3a → T1 → T3b → T0), PROGRESS.txt обновляется, процессы живы
CHECK: `cat data/regen/gl3v/XGBTIK/PROGRESS.txt; kill -0 $(cat data/regen/gl3v/XGBTIK/logs/krug1.pid)`
EXPECT: готово растёт, процесс жив
EVIDENCE: закрыт перепроверкой дирижёра 05.12 06:21 — прогон завершён (последняя строка `krug1.log` — `КОНЕЦ`); ранее: «идёт, pid — см. ZHURNAL_tik.md»

### G14. Круг 1 посчитан целиком (459 + 459 + 459 + 27 ячеек)
CHECK: `tail -1 data/regen/gl3v/XGBTIK/logs/krug1.log` (строка `КОНЕЦ`) и `ls data/regen/gl3v/XGBTIK/cells/*/*.json | wc -l`
EXPECT: `КОНЕЦ`, 1404 json, ошибок в логе нет
EVIDENCE: закрыт перепроверкой дирижёра 05.12 06:21 — `tail -1 krug1.log`: `КОНЕЦ`; json в cells/T3a, T1, T3b, T0: 1404 (459 + 459 + 459 + 27); ранее: «идёт»

### G15. Тесты выбора и поправок ловят мутанты V1, V2, V3, V7, V9, V11
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_vybor.py -q; git status --short models_v2/gl3v/xgbtik`
EXPECT: 12 passed; статус каталога кода пуст
EVIDENCE: 12 passed (04.12); 56 passed во всех `test_gl3v_xgbtik_*.py`; `git status --short models_v2/gl3v/xgbtik` пуст. ЗАКРЫТ

### G16. Генератор отчёта круга: тесты с мутантами, сухой режим на реальных данных, full не открыт
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_*.py -q; python3 -m models_v2.gl3v.xgbtik.otchet_run --suhoj --stupeni T3a; ls docs/plany/xgb/tik/POPYTKI.csv docs/plany/xgb/tik/krug_1`
EXPECT: все passed; `--suhoj` — 459 из 459, М17 dev совпал с OCENKA_dev.csv, «ошибок нет»; POPYTKI.csv и krug_1 отсутствуют (ls: нет такого файла)
EVIDENCE: 90 passed (04.12); suhoj T3a: 9 строк «совпало», «сухая проверка: ошибок нет»; POPYTKI.csv и krug_1 не созданы. ЗАКРЫТ

## Лист Т-ступени-2 (Т5а, Т6а/б/в, Т7, Т7-6, Т6-5а), 04.12.2026

### G17. Сетка Т5: 34 точки (32 LHS, зерно 2812 + 2 явные), диапазоны, sha в VHODY_SHA.csv
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st2_setka.py -q`
EXPECT: passed; мутанты (зерно, без явных точек, λ вне диапазона, 5 входов Т7) пойманы
EVIDENCE: см. итог всех тестов в G20. sha SETKA_T5 `d022a15f…db1d15` записан в VHODY_SHA.csv. ЗАКРЫТ

### G18. Общий выбор: минимум среднего по 17 бумагам (не медиана, не одна бумага), одна точка на (h, Y), кривые своего источника, будущее не видно
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st2_vybor.py -q`
EXPECT: passed; мутанты пойманы (медиана, первая бумага, max, чужой год, выбор по бумаге, чужой источник, t⁺ в году Y, s²-вал финальной моделью)
EVIDENCE: см. G20. ЗАКРЫТ

### G19. Ключ кэша новых ступеней содержит sha st2-модулей, sha своей сетки и ключи ячеек источника; прежние шесть файлов не тронуты
CHECK: `git status --short models_v2/gl3v/xgbtik/{cell,windows,consts,grid,store,run}.py`
EXPECT: пусто (и тест `test_key_depends_on_grid_code_and_source` зелёный)
EVIDENCE: пусто (04.12 16:07). ЗАКРЫТ

### G20. Все тесты xgbtik зелёные
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_*.py -q`
EXPECT: все passed
EVIDENCE: 116 passed in 55 s (04.12). ЗАКРЫТ

### G21. Ячейки новых ступеней: T7, T6a, T7_6 — 459 из 459, формат, dev; T5a, T6_5a идут
CHECK: `python3 -m models_v2.gl3v.xgbtik.st2_otchet --suhoj --stupeni T7,T6a,T7_6`; `tail data/regen/gl3v/XGBTIK/logs/st2.log`
EXPECT: «ошибок нет»; в логе нет «ОШИБКА»
EVIDENCE: «сухая проверка: ошибок нет» для T7, T6a, T7_6 (04.12 16:06); T5a, T6_5a — закрыто перепроверкой дирижёра 05.12 06:21: по 459 из 459 ячеек, `grep -c ОШИБКА logs/st2.log` = 0 (ранее: «идёт», PROGRESS_st2.txt)

## Лист Т-ступени-3 (04.12.2026 16:1x): закрыто 4 из 6; G22–G23 — идут

### G17s3. Окно W = 2, 3, 4 и общий выбор Т6_4х_W; Т2п; единые команды
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st3_okno.py tests/test_gl3v_xgbtik_st3_t2p.py -q`
EXPECT: окна — известный ответ перебором (n обучения/валидации/итога), 4 мутанта окна + «валидационный год в настройке» + «чужой W у Т6» + «Т6 без окна» + «будущее» + Т2п (s²/2; s²-вал) пойманы
EVIDENCE: `17 passed` (окна) и `9 passed` (Т2п). ЗАКРЫТ

### G18s3. Все `tests/test_gl3v_xgbtik_*.py` зелёные, ключ кэша прежних ступеней не тронут
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest $(ls tests/test_gl3v_xgbtik_*.py) -q`; `git status --short models_v2 tests`
EXPECT: все passed; изменены только ocenka.py, otchet_metrika.py, otchet_run.py + новые st3_*; cell/windows/consts/grid/store/run, st2_* — не в списке
EVIDENCE: `142 passed in 91 s`; в статусе только `M ocenka.py otchet_metrika.py otchet_run.py` и `?? st3_*`, тесты st3. ЗАКРЫТ

### G19s3. Прежние формы не меняются; Т2п — новая попытка
CHECK: тесты `test_report_metrics_only_opened_forms_and_old_values_equal`, `test_dev_four_forms_known_answer_and_old_forms_unchanged`, `test_t2p_is_new_attempt_old_forms_are_repeats`
EXPECT: значения exp/T2a/T2b при четырёх формах = при трёх (побитно, ==); (ступень, T2p) — новая попытка, exp/T2a/T2b открытых ступеней — повторные просмотры
EVIDENCE: passed (в составе 9). Сверка `--check --krug 1` на реальных данных НЕ запускалась (читает full открытых ступеней; не поручено). ЗАКРЫТ по синтетике
**Отступление:** четвёртая форма включается в процессе единых команд (`st3_forms.enable()`), в `ocenka.FORMS` по умолчанию остаются три — иначе падают прежние тесты (`SHIFT` в `otchet_helpers`), которые лист менять не вправе.

### G20s3. Первые ячейки T4a_2 посчитаны, окно видно в мета
CHECK: `ls data/regen/gl3v/XGBTIK/cells/T4a_2 | wc -l`; json ячейки `AFLT_h1_2017`: `window`, `n_train_final`
EXPECT: ячейки есть; window = 2; n_train_final < n_train_final у T3a (расширяющееся окно)
EVIDENCE: 56 файлов к 16:20; `window 2, n_train_final 501` против 645 у T3a. ЗАКРЫТ

### G22. T4a_2 → T4a_3 → T4a_4 → T6_4a_2/3/4 (2×1)
CHECK: `cat data/regen/gl3v/XGBTIK/PROGRESS_st3.txt`; `grep -c ОШИБКА data/regen/gl3v/XGBTIK/logs/st3.log`
EXPECT: по 459 из 459; ошибок 0
EVIDENCE: закрыт перепроверкой дирижёра 05.12 06:21 — T4a_2, T4a_3, T4a_4, T6_4a_2, T6_4a_3, T6_4a_4: по 459 из 459 ячеек; `grep -c ОШИБКА logs/st3.log` = 0 (ранее: «идёт; pid `logs/st3.pid`»)

### G23. Очередь: T6b,T6v → T4b_* → T6_4b_* → T4_* → T6_4_* после st2.pid и krug1.pid
CHECK: `cat data/regen/gl3v/XGBTIK/logs/st3_queue.log`; `PROGRESS_st3_ochered.txt`
EXPECT: «КОНЕЦ очереди»; по 459 из 459
EVIDENCE: закрыт перепроверкой дирижёра 05.12 08:40 — T6b, T6v, T4b_2, T4b_3, T4b_4, T6_4b_2/3/4, T4_2, T4_3, T4_4, T6_4_2/3/4: по 459 из 459 ячеек; `grep -c ОШИБКА` в `st3_queue.log` и `st3b.log` = 0. Очередь была остановлена дирижёром 04.12 22:01 на T4b_4 (415 из 459) и возобновлена 05.12 06:19 той же командой `st3_run` (pid `logs/st3b.pid`, `PROGRESS_st3b.txt`); готовые ячейки переиспользованы по ключу кэша (ранее: «ждёт; pid `logs/st3_queue.pid`»)

### G24. Т9 (опорный уровень): тождество base_margin, правило замены, экстраполяция, 8+ мутантов
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st4_marzha.py tests/test_gl3v_xgbtik_st4_mutanty.py -q`
EXPECT: модель с 0 деревьев / нулевыми листами = ровно base_margin; шум-0 ячейка даёт ŷ = ln(x_t); экстраполяция в 10 раз выше максимума — с опорой да, без неё нет; мутанты (t+1, без маржи при прогнозе / в кривой / в s²-вал, чужая бумага, x ≤ 0 и inf без замены, rv_w→rv_d, среднее по всем строкам) пойманы
EVIDENCE: `25 passed`. ЗАКРЫТ

### G25. Все `tests/test_gl3v_xgbtik_*.py` зелёные, файлы ключа кэша идущих прогонов не тронуты
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest $(ls tests/test_gl3v_xgbtik_*.py) -q`; `git status --short models_v2 tests`
EXPECT: все passed; в статусе только новые `?? st4_*` и `?? test_..._st4_*` (ни одной `M`)
EVIDENCE: `167 passed in 90 s`; статус — только `??` (st4_cell/ocenka/otchet/run/stages, два теста). ЗАКРЫТ

### G26. Шкала опоры и цели совпадает (стоп-условие карточки)
CHECK: `matrica_234.parquet` (строки ≤ 2021): среднее ln по rv_d / rv_w / rv_m / y1; json первой ячейки T9n_a (`bm_mean_final`, `y_mean_final`)
EXPECT: одна шкала (дневная RV, не годовая)
EVIDENCE: средние ln (≤ 2021): rv_d −8,217; rv_w −8,080; rv_m −7,984; y1 −8,217 (rv_annualized −1,344 — не используется). SBER h5 2017 T9n_a: bm −8,082 / y −8,168. ЗАКРЫТ. Замечание: rv_d на день t = RV дня t−1 (проверено на SBER 09–10.06.2014), собственный `rv` дня t остаётся среди входов.

### G27. Прогон T9n_a → T9d_a → T9m_a → T6_9n_a → T6_9d_a → T6_9m_a (3×1)
CHECK: `cat data/regen/gl3v/XGBTIK/PROGRESS_st4.txt`; `grep -c ОШИБКА data/regen/gl3v/XGBTIK/logs/st4.log`
EXPECT: по 459 из 459; ошибок 0
EVIDENCE: закрыт перепроверкой дирижёра 05.12 06:21 — T9n_a, T9d_a, T9m_a, T6_9n_a, T6_9d_a, T6_9m_a: по 459 из 459 ячеек; `grep -c ОШИБКА logs/st4.log` = 0 (ранее: «идёт; pid `logs/st4.pid`, на 17:13 — T9n_a 78+ ячеек, ошибок 0»)

### G28. Т10_a: зерно 42 побитно воспроизводит ŷ T6_5a; усреднение, s², точка источника, 12 мутантов
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st5_seeds.py tests/test_gl3v_xgbtik_st5_real.py -q`
EXPECT: независимый пересчёт совпал; мутанты пойманы; реальная ячейка SBER h5 2017: `np.array_equal` ŷ_42 и T6_5a
EVIDENCE: `14 passed`; реальная ячейка — точка 32, n 500, совпало побитно. ЗАКРЫТ

### G29. Прогон T10_a (3×1)
CHECK: `cat data/regen/gl3v/XGBTIK/PROGRESS_st5.txt`; `grep -c ОШИБКА data/regen/gl3v/XGBTIK/logs/st5.log`
EXPECT: 459 из 459; ошибок 0
EVIDENCE: `T10_a: готово 459 из 459`, ошибок 0 (17:58). ЗАКРЫТ

### G30. Очередь T5b → T6_5b → T10_b (5×1) после krug1.pid и st5.pid
CHECK: `cat data/regen/gl3v/XGBTIK/logs/st5_queue.log`; `PROGRESS_st5_ochered.txt`
EXPECT: «КОНЕЦ очереди»; по 459 из 459
EVIDENCE: закрыт перепроверкой дирижёра 05.12 06:21 — T5b, T6_5b, T10_b: по 459 из 459 ячеек; `grep -c ОШИБКА logs/st5_queue.log` = 0 (ранее: «ждёт; pid `logs/st5_queue.pid`»)

### G31. Все `tests/test_gl3v_xgbtik_*.py` зелёные, файлы ключа кэша не тронуты
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest $(ls tests/test_gl3v_xgbtik_*.py) -q`; `git status --short models_v2 tests`
EXPECT: все passed; в статусе только `??`
EVIDENCE: `181 passed in 79 s`; статус — только `??` (st5_* и два теста). ЗАКРЫТ

## Лист Т-ступени-6 (Т12, форма Т2в, Т11), 04.12.2026

### G32. Общий выбор Т12: якоря 2017…Y, равные веса годов; s²_в: своя бумага, якоря ≤ Y, ddof = 1; отбор Т11 по моделям Y−1, k; мутанты
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st6_pick.py tests/test_gl3v_xgbtik_st6_stages.py -q`
EXPECT: известные ответы (независимый перебор) и мутанты пойманы: кривая якоря Y+1, вес по числу строк, кривые Т11 из T5a, s²_в по всем бумагам / с якорем Y+1 / ddof = 0, отбор по моделям якоря Y, k подменён
EVIDENCE: `19 passed`. ЗАКРЫТ

### G33. Ячейка Т12/Т11, остатки валидации, пересчёт остатков, форма Т2в
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st6_cell.py -q`
EXPECT: независимый пересчёт xgboost совпал; мутанты пойманы (остатки по итоговой модели, модель без валидационного года с ним, пересчёт по итоговому обучению, нет проверки якоря 2017); Т2в = exp(ŷ + s²_в/2) по известному ответу; неполные остатки — ступень «не готова»
EVIDENCE: `10 passed`. ЗАКРЫТ

### G34. T12_a: 459 из 459; якорь 2017 побитно = T6_5a
CHECK: `cat data/regen/gl3v/XGBTIK/PROGRESS_st6.txt`; `grep -c ОШИБКА data/regen/gl3v/XGBTIK/logs/st6.log`; сверка точки, n, ŷ, s²_вал T12_a и T6_5a на якоре 2017 (17 × 3)
EXPECT: 459 ячеек; ошибок 0; расхождений 0 из 51
EVIDENCE: 459 json; ошибок 0; расхождений 0 из 51 (18:15). ЗАКРЫТ

### G35. Остатки Т2в: T6_5a, T10_a, T12_a, T6a, T3a, T6_4a_3 — 459 из 459, s² пересчёта = s2_val ячейки
CHECK: `python3 -c "from models_v2.gl3v.xgbtik import st6_ostatki as O; print([O.ready(s) for s in ('T6_5a','T10_a','T12_a','T6a','T3a','T6_4a_3')])"`
EXPECT: (459, 459) у всех шести
EVIDENCE: (459, 459) ×6, ошибок сверки 0 (18:19). ЗАКРЫТ

### G36. Прогон T11_8 и T11_12 (3×1)
CHECK: `tail -3 data/regen/gl3v/XGBTIK/logs/st6.log`; `grep -c ОШИБКА data/regen/gl3v/XGBTIK/logs/st6.log`; `ls data/regen/gl3v/XGBTIK/cells/T11_8 | grep -c json`
EXPECT: «КОНЕЦ»; по 459 json; ошибок 0
EVIDENCE: закрыт перепроверкой дирижёра 05.12 06:21 — T11_8, T11_12: по 459 из 459 ячеек; `grep -c ОШИБКА logs/st6.log` = 0 (ранее: «идёт; pid `logs/st6.pid`»)

### G37. Единые команды dev с пятью формами; фильтр не обрезает общий csv
CHECK: `python3 -m models_v2.gl3v.xgbtik.st6_ocenka --stupen T6_5a,T12_a`
EXPECT: файл `OCENKA_dev_5form_T6_5a+T12_a.csv`, пять форм, T6_5a exp = 0,3020 / 0,4463 / 0,6590
EVIDENCE: 720 строк; T6_5a exp 0,3020 / 0,4463 / 0,6590. ЗАКРЫТ

### G38. Все `tests/test_gl3v_xgbtik_*.py` зелёные, файлы ключа кэша не тронуты
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest $(ls tests/test_gl3v_xgbtik_*.py) -q`; `git status --short models_v2 tests`
EXPECT: все passed; в статусе только `??`
EVIDENCE: `210 passed in 71 s` (до st6-тестов 181 + 29); статус — только `??`. ЗАКРЫТ

## Лист Т-ступени-7 (Т13, опора — линейная HAR), 04.12.2026

### G39. Тесты st7: известный ответ + мутанты
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st7_cell.py tests/test_gl3v_xgbtik_st7_mutanty.py -q`
EXPECT: все passed (15 + 21; мутанты: регрессия с валидационным / прогнозным годом, чужая и общая опора, опора не подана при прогнозе / в кривую / в s²-вал / в s²-обуч, уровни вместо логарифмов (признаки и цель), x ≤ 0 и inf, будущий якорь в общем выборе)
EVIDENCE: `15 passed` + `21 passed`. ЗАКРЫТ

### G40. Все `tests/test_gl3v_xgbtik_*.py` зелёные; прежние файлы ключа кэша не тронуты
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest $(ls tests/test_gl3v_xgbtik_*.py) -q`; `git status --short models_v2 tests`
EXPECT: все passed; в статусе только `??`
EVIDENCE: `250 passed in 163 s` (19:20); статус — только `??` (новые st7_*.py и два теста). ЗАКРЫТ

### G41. T13_0, T13_a, T6_13_a: 459 из 459, ошибок 0, остатки Т2в 459 из 459
CHECK: `grep КОНЕЦ data/regen/gl3v/XGBTIK/logs/st7.log`; `grep -c ОШИБКА data/regen/gl3v/XGBTIK/logs/st7.log`; `python3 -c "from models_v2.gl3v.xgbtik import st6_ostatki as O; print([O.ready(s) for s in ('T13_0','T13_a','T6_13_a')])"`
EXPECT: КОНЕЦ по обоим пакетам якорей; ошибок 0; (459, 459) ×3
EVIDENCE: см. ZHURNAL_tik.md, запись «Лист Т-ступени-7» (проверено на последнем шаге). 

### G42. T13_5a и T12_13_a
CHECK: `cat data/regen/gl3v/XGBTIK/PROGRESS_st7.txt`; `tail -3 data/regen/gl3v/XGBTIK/logs/st7.log`
EXPECT: «КОНЕЦ»; по 459 json
EVIDENCE: закрыт перепроверкой дирижёра 05.12 06:21 — T13_5a, T12_13_a: по 459 из 459 ячеек; `grep -c ОШИБКА logs/st7.log` = 0 (ранее: «идёт; pid `logs/st7.pid`»)

## Лист Т-отчёт-2 (правило X-012, форма отчёта X-011), 04.12.2026

### G43. Сводка по одностороннему правилу: тесты на известном ответе и мутанты
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_otchet2_pravilo.py tests/test_gl3v_xgbtik_otchet2_svodka.py -q`
EXPECT: все passed (мутанты: модуль вместо max(0, ·); граница 5 % и 5,01 %; планка 3 % при B = 3,2 %; Б по общей B; при равной мере не по dev (А и Б); равенство только точное и шире 0,1 п. п.; Т0 кандидатом; сводка добавляет попытку)
EVIDENCE: `24 passed in 72 s`. ЗАКРЫТ

### G44. Сводка на реальных данных: попыток 0, сверка, прежние графы STUPENI.csv без изменений
CHECK: `python3 -m models_v2.gl3v.xgbtik.otchet_run --svodka` затем `--svodka --check`; `wc -l docs/plany/xgb/tik/POPYTKI.csv`; `python3 -m models_v2.gl3v.xgbtik.st7_otchet --check --krug 1`
EXPECT: «попыток добавлено 0, повторных просмотров 85; записано 7 файлов»; «сверка: 7 файлов совпали»; POPYTKI.csv — 86 строк (md5 прежний); прежние графы krug_1/STUPENI.csv совпали построчно со старым файлом
EVIDENCE: см. ZHURNAL_tik.md, запись «Лист Т-отчёт-2» (20:26: 0 попыток, 85 строк в PROSMOTRY.csv; сверка 7 файлов совпала; POPYTKI.csv md5 cca4aa34… до и после; 85 из 85 строк, все прежние графы равны).

### G45. Все `tests/test_gl3v_xgbtik_*.py` зелёные; файлы ключей кэша не тронуты
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest $(ls tests/test_gl3v_xgbtik_*.py) -q`; `git status --short models_v2 tests`
EXPECT: все passed; изменены только `otchet_{popytki,run,tablicy}.py`, остальное — `??`
EVIDENCE: `327 passed in 300 s` (включая st8-тесты другого листа, присутствовавшие в каталоге на момент прогона); статус — `M` только у трёх файлов `otchet_*.py`. ЗАКРЫТ

## Лист Т-ступени-8 (круг 2: Т14, Т6_14), 04.12.2026

### G46. Тесты st8: независимый пересчёт, известные ответы, реальная ячейка, мутанты
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st8_cell.py tests/test_gl3v_xgbtik_st8_mutanty.py -q`
EXPECT: все passed; α = 1 и W = 50 на реальной ячейке SBER h5 2017 дают ŷ T13_a побитно; мутанты пойманы (окно W + 1; опора с валидационным / прогнозным годом; деревья на окне опоры; α ↔ 1 − α; α проигнорирована; fb по всем строкам; j из t+1; j проигнорирована; j без защиты; p4 с чужим входом; p122 = 23; общий выбор по кривым другой ступени — в коде и в таблице)
EVIDENCE: `28 passed` + `25 passed` (04.12 20:20). ЗАКРЫТ

### G47. Все `tests/test_gl3v_xgbtik_*.py` зелёные; файлы ключей кэша не тронуты
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest $(ls tests/test_gl3v_xgbtik_*.py) -q`; `git status --short models_v2 tests`
EXPECT: все passed; мои файлы — только `??` (st8_*.py, тесты st8)
EVIDENCE: `303 passed in 201 s` (20:22; в каталоге были и правки `otchet_*.py` другого листа). Мои файлы — только `??`; прежние файлы ключей (cell, windows, consts, grid, store, run, st2–st7) не менялись. ЗАКРЫТ

### G48. Прогон круга 2: 16 ступеней, 459 из 459, ошибок 0, остатки Т2в 459 из 459
CHECK: `cat data/regen/gl3v/XGBTIK/PROGRESS_st8.txt`; `grep -c ОШИБКА data/regen/gl3v/XGBTIK/logs/st8.log`; `tail -2 data/regen/gl3v/XGBTIK/logs/st8.log | cut -c1-80`; `python3 -c "from models_v2.gl3v.xgbtik import st6_ostatki as O, st8_stages as S; S.register(); print([O.ready(s) for s in S.ORDER])"`
EXPECT: «КОНЕЦ»; ошибок 0; (459, 459) ×16
EVIDENCE: закрыт перепроверкой дирижёра 05.12 06:21 — 16 ступеней круга 2 (T14j, o2, o3, o4, u50, u75, p4, p122 и их T6_14*): по 459 из 459 ячеек; `grep -c ОШИБКА logs/st8.log` = 0; ранее: (идёт; pid `logs/st8.pid`; на 21:25 — T14u75, T6_14u75, T14u50, T6_14u50 по (459, 459), ошибок 0)

### G49. Единая команда dev с пятью формами видит ступени круга 2
CHECK: `python3 -m models_v2.gl3v.xgbtik.st8_ocenka --stupen T6_14u75,T6_14u50,T6_13_a`
EXPECT: файл `OCENKA_dev_5form_T6_14u75+T6_14u50+T6_13_a.csv`, 1080 строк, пять форм; T6_13_a exp = 0,3066 / 0,4642 / 0,7072 (как прежде)
EVIDENCE: 1080 строк; T6_13_a exp 0,3066 / 0,4642 / 0,7072; T6_14u75 exp 0,3043 / 0,4650 / 0,7108; T6_14u50 exp 0,3041 / 0,4656 / 0,7111 (21:25). ЗАКРЫТ

## Лист Т-формы-3 (формы Т2с, `--formy`, T13_0 — справка)

### G50. Формы Т2с: тождество c = 0,25 и 0,50 с Т2п и Т2а на реальной ступени
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st9_forms.py -q`
EXPECT: все passed; в том числе `test_identity_on_real_stage_dev_window` (T12_13_a, T6_13_a, h1, окно dev, `np.array_equal`) и три мутанта (c перепутаны; s²-вал; c к s)
EVIDENCE: `11 passed` (04.12 21:30). ЗАКРЫТ

### G51. `--formy` открывает только названные пары; сводка с восемью формами; T13_0 — справка
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st9_otchet.py -q`
EXPECT: все passed; мутанты пойманы: `--formy` открыл лишнюю форму / не ограничил список; T13_0 в выборе А и Б (три варианта отсечки)
EVIDENCE: `5 passed` (04.12 21:40; вместе с G50 — `16 passed in 61 s`). ЗАКРЫТ

### G52. Все `tests/test_gl3v_xgbtik_*.py` зелёные; файлы ключей кэша не тронуты
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_*.py -q`; `git status --short models_v2 tests`
EXPECT: все passed; M — только `otchet_{odnost,svodka,svodka_csv,svodka_md}.py`, остальное `??`
EVIDENCE: `343 passed in 232 s` (04.12 21:48); M — только эти четыре файла. ЗАКРЫТ

### G53. Открытие форм Т2с (7 ступеней × 3 формы, круг 2) и сводка
CHECK: `python3 -m models_v2.gl3v.xgbtik.st9_otchet --otkryt --stupeni T12_13_a,T12_a,T6_13_a,T6_14u75,T6_14u50,T10_a,T6_5a --formy T2c30,T2c35,T2c40 --krug 2 --da "<строка решения дирижёра>"`; `st9_otchet --svodka`; `st9_otchet --svodka --check`; `wc -l docs/plany/xgb/tik/POPYTKI.csv`
EXPECT: попыток добавлено 21 (было 105); сводка записана; сверка совпала; 127 строк с шапкой
EVIDENCE: `127` строк (126 попыток), «сверка: 8 файлов совпали» (04.12 21:53); T12_13_a: T2c30 B = 4,21 %, T2c35 B = 3,85 %, T2c40 B = 4,25 %; картина А — T12_13_a · T2c35, B = 3,85 %; T13_0 в выбор не вошла. ЗАКРЫТ

## Лист Т-ступени-10 (круг 3, Т15: опора на компонентах дня t)

### G60. Компоненты дня t совпадают с запаздывающими признаками снимка; j0 — в [0, 1]
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st10_real.py -q`
EXPECT: passed: rv_d(t+1) = d0(t), rv_w(t+1) = w0(t), rv_m(t+1) = m0(t) с допуском 1e-12 по всем бумагам; j0 в [0, 1], j0 = 0 при rv ≤ 0; будущее со 2-го дня года Y не меняет модель и прогноз 1-го дня
EVIDENCE: `3 passed` (04.12 22:35); максимум расхождения 0,0. ЗАКРЫТ

### G61. Ячейки T15* = независимый пересчёт; мутанты пойманы
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st10_cell.py tests/test_gl3v_xgbtik_st10_mutanty.py tests/test_gl3v_xgbtik_st10_otchet.py -q`
EXPECT: все passed (16 + 19 + 5); мутанты: w0 / m0 с t+1, окно 6 / без дня t, смесь бумаг, обрезка окна, j0 из t+1, опора с валидационным / прогнозным годом, 23 входа, чужой источник, справки выпали
EVIDENCE: `40 passed` (04.12 22:36). ЗАКРЫТ

### G62. Все `tests/test_gl3v_xgbtik_*.py` зелёные; ключи кэша идущих прогонов не тронуты
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_*.py -q`; `git status --short models_v2 tests`
EXPECT: все passed; M — только `otchet_odnost.py` и `otchet_svodka_md.py`, остальное `??`
EVIDENCE: `386 passed in 369 s` (04.12 22:37); M — только эти два файла. ЗАКРЫТ

### G63. T15_0 и T15j_0 посчитаны (459 из 459), dev М17 против T13_0
CHECK: `python3 -m models_v2.gl3v.xgbtik.st10_ocenka --stupen T15_0,T15j_0,T13_0`
EXPECT: T13_0 exp = 0,3633 / 0,4239 / 0,5625, Т2а = 0,3305 / 0,3842 / 0,5030 (как в листе 7)
EVIDENCE: T13_0 — совпало; T15_0 exp 0,3097 / 0,4117 / 0,5613, Т2а 0,2842 / 0,3733 / 0,5019; T15j_0 exp 0,3089 / 0,4120 / 0,5616, Т2а 0,2841 / 0,3739 / 0,5020 (04.12 22:28). ЗАКРЫТ

### G64. Цепочки T15_5 → T12_15 и T15j_5 → T12_15j досчитаны (идут)
CHECK: `cat data/regen/gl3v/XGBTIK/PROGRESS_st10.txt data/regen/gl3v/XGBTIK/PROGRESS_st10j.txt; grep -c ОШИБКА data/regen/gl3v/XGBTIK/logs/st10.log data/regen/gl3v/XGBTIK/logs/st10j.log`
EXPECT: по 459 из 459 у T15_5, T12_15, T15j_5, T12_15j; ошибок 0
EVIDENCE: закрыт перепроверкой дирижёра 05.12 06:21 — T15_5, T12_15, T15j_5, T12_15j: по 459 из 459 ячеек; `grep -c ОШИБКА` в `st10.log`, `st10j.log` = 0; ранее: (запуск 22:27, pid в `logs/st10.pid`, `logs/st10j.pid`; к 22:38 — T15_5 64 из 255 на 2017–2021, ошибок 0). ОТКРЫТ — идёт

## Лист Т-тесты-13 (замечания независимой проверки T12_13_a · T2c35, `VERIFY_TIK_T13.md` п. 7)

### G65. Мутанты M09, M12, M15 ловятся; st9-тест не зависит от реальных ячеек; боевой код не тронут
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_t13_dop.py tests/test_gl3v_xgbtik_st9_forms.py -q`; `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_*.py -q`; `git status --short models_v2/gl3v/xgbtik`
EXPECT: все passed; для M09 / M12 / M15 тест на мутанте падает (фрагмент мутации найден); st9-тест проходит и на копии без `data/`; вывод git status пуст
EVIDENCE: `8 passed` (t13_dop); все `tests/test_gl3v_xgbtik_*.py` явным списком — `394 passed in 375 s` (05.12 00:08); мутанты: M15 — на `fallback_final` / `fallback_tune`, M09 — на числе раундов бустера, M12 — оба набора; `test_st9_ocenka_writes_eight_forms` на чистой копии (без `data/`): старый вариант FAILED (0 строк), новый passed; `git status --short models_v2/gl3v/xgbtik` — пусто. ЗАКРЫТ

## Лист Т-ступени-11 (круг 4, Т16: состав опоры; формы Т2с15, Т2с20)

### G66. Проверка сдвига `rv_IMOEX` (Д1) и сверка q0 / sn0 с данными; будущее не влияет (T16q, T16s, T16r)
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st11_real.py -q`
EXPECT: passed: максимум корреляции `rv_IMOEX` на k = 0 (контроль: `…_lag1` — на k = −1); q0(t) = rv_q(t+1) побитно; sn0 в [0, 1], rsv_pos + rsv_neg = rv; подмена будущего со 2-го дня года Y не меняет модель и прогноз 1-го дня
EVIDENCE: `5 passed` (05.12 01:13); корреляции по k = −2…+2: 0,626 / 0,684 / 0,797 / 0,675 / 0,620, по приращениям максимум +0,474 на k = 0. ЗАКРЫТ

### G67. Ячейки T16* = независимый пересчёт; мутанты пойманы
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st11_cell.py tests/test_gl3v_xgbtik_st11_mutanty.py -q`
EXPECT: все passed; мутанты: q0 с t+1 / окно 67 / чужие бумаги, sn0 с t+1 / без защит, рынок с t+1, заглушка по всем строкам, опора с валидационным / прогнозным годом, деревья T16q на 25 входах, медиана в общем выборе, общий выбор по одному году / чужому источнику, n_estimators = 2000
EVIDENCE: `44 passed` (05.12 01:12): 25 + 19. ЗАКРЫТ

### G68. Формы Т2с15, Т2с20; справки T16*_0 в SPRAVKA; единые команды st11_*
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st11_forms.py tests/test_gl3v_xgbtik_st10_otchet.py -q`
EXPECT: все passed: exp(ŷ + c·s²-обуч), c = 0,15 / 0,20; побитное тождество c = 0,25 → Т2п, 0,50 → Т2а; `--formy T2c15,T2c20` открывает только эти пары, `--svodka` их не теряет; мутанты (c перепутаны, s²-вал, c к s, сводка на восьми формах, `--formy` без новых форм, справки выпали) пойманы
EVIDENCE: `17 passed` (st11_forms, 05.12 01:21); `test_gl3v_xgbtik_st10_otchet.py` — в итоговом прогоне G69 (проверка состава `SPRAVKA` — `>=`). ЗАКРЫТ

### G69. Все `tests/test_gl3v_xgbtik_*.py` зелёные; ключи кэша идущих прогонов не тронуты
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest $(ls tests/test_gl3v_xgbtik_*.py) -q`; `git status --short models_v2 tests | grep -v '^??'`
EXPECT: все passed; M — только `otchet_odnost.py` и `tests/test_gl3v_xgbtik_st10_otchet.py`
EVIDENCE: `460 passed in 425 s` (05.12 01:27, явным списком файлов; до правки фикстуры `ten` — 1 failed: `test_inputs_of_stages`, словари ступеней не возвращались после `st11_otchet.main`; исправлено в тесте st11); M — только `otchet_odnost.py` и `tests/test_gl3v_xgbtik_st10_otchet.py`. ЗАКРЫТ

### G70. T16q_0, T16s_0, T16r_0 посчитаны (459 из 459), dev М17 против T15_0
CHECK: `python3 -m models_v2.gl3v.xgbtik.st11_ocenka --stupen T16q_0,T16s_0,T16r_0,T15_0`
EXPECT: T15_0 exp = 0,3097 / 0,4117 / 0,5613, Т2а = 0,2842 / 0,3733 / 0,5019
EVIDENCE: T15_0 совпала; exp h1 / h5 / h22: T16q_0 0,3153 / 0,4255 / 0,5941; T16s_0 0,3091 / 0,4120 / 0,5604; T16r_0 0,3059 / 0,4062 / 0,5648; Т2а: 0,2861 / 0,3794 / 0,5225; 0,2838 / 0,3734 / 0,5012; 0,2805 / 0,3682 / 0,5021 (05.12 01:02). ЗАКРЫТ

### G71. Цепочки T16x_5 → T12_16x (x = q, s, r) досчитаны (идут)
CHECK: `cat data/regen/gl3v/XGBTIK/PROGRESS_st11q.txt data/regen/gl3v/XGBTIK/PROGRESS_st11s.txt data/regen/gl3v/XGBTIK/PROGRESS_st11r.txt; grep -c ОШИБКА data/regen/gl3v/XGBTIK/logs/st11q.log data/regen/gl3v/XGBTIK/logs/st11s.log data/regen/gl3v/XGBTIK/logs/st11r.log`
EXPECT: по 459 из 459 у T16x_5 и T12_16x; ошибок 0
EVIDENCE: закрыт перепроверкой дирижёра 05.12 06:21 — T16q_5, T12_16q, T16s_5, T12_16s, T16r_5, T12_16r: по 459 из 459 ячеек; `grep -c ОШИБКА` в `st11q.log`, `st11s.log`, `st11r.log` = 0; ранее: (запуск 01:01, pid в `logs/st11q.pid`, `st11s.pid`, `st11r.pid`; к 01:19 — T16x_5 по ≈ 80 из 255 на 2017–2021, ошибок 0). ОТКРЫТ — идёт

### G72. Проект таблицы гиперпараметров и описания модели (версия из `svodka/VYBOR.csv`, картина А); генератор и тесты
CHECK: `OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.tabl_run --check; OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_tabl_*.py -q; OMP_NUM_THREADS=1 python3 -m pytest $(ls tests/test_gl3v_xgbtik_*.py) -q; git status --short models_v2 tests | grep -v '^??'`
EXPECT: `--check` — «совпадает (4 файлов)», код 0, ничего не пишет; tabl-тесты все passed (значения-образцы; мутанты: вне диапазона = «да» (всегда / открытый интервал), самое частое по бумагам, ничья → большее, версия не из VYBOR.csv (константа / картина Б), `--check` пишет, sd ddof = 0, коэффициенты не того якоря, n_estimators-граница, угол сетки; сканер: число и строка с числом в тексте генератора); все `tests/test_gl3v_xgbtik_*.py` passed; M-файлов в `models_v2`, `tests` нет (прежние `models_v2/gl3v/xgbtik/*.py` не тронуты)
EVIDENCE: `--check` — «совпадает (4 файлов): версия T12_15 · T2p», код 0 (05.12 02:01); `53 passed in 17 s` (tabl_*; 11 мутантов пойманы AssertionError, сценарии проходят на настоящем пакете); `513 passed in 578 s` (все xgbtik, явным списком, 05.12 01:50–02:00 при 12 боевых процессах); `git status` — только `??` новых файлов. Независимый пересчёт таблицы по json (тест `tabl_real`) нашёл и исправил потерю точности вывода (`:g` → 33.6817 вместо 33.681722). Версия T12_15 · T2p: все 27 пар (h, якорь) внутри диапазонов таблицы 2.6 — да; угол «самая регуляризованная» — 23 из 27 пар (h1 6, h5 9, h22 8), n_estimators = 500 — 27 из 27; входов 25; число листьев не сохранено. ЗАКРЫТ

## Лист Т-ступени-12 (круг 5, Т17: T17l, T17p, T17o), 05.12.2026

### G73. Проверка сдвига объёма: `volume` дня t — того же дня, что `rv`
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st12_real.py -q -k "volume_shift or d1_equals"`
EXPECT: passed: максимум корреляции ln volume_d с ln rv_{d+k} (k = −2…+2) на k = 0 (уровни и приращения), контроль на запаздывающем `rv_d` — на k = +1; d1(t) = rv_d(t) побитно
EVIDENCE: `3 passed` (05.12 03:40); значения — первой строкой в `ZHURNAL_tik.md` (k = 0: 0,433 уровни / +0,545 приращения; соседи ≤ 0,284 / ≤ −0,053). ЗАКРЫТ

### G74. Тесты нового кода: компоненты, опора l / p / o, пол, ячейки, мутанты, справки; все `tests/test_gl3v_xgbtik_*.py` зелёные
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest $(ls tests/test_gl3v_xgbtik_*.py) -q`
EXPECT: все passed; мутанты st12 (d1 / d2 из t+1 и t, лишний лаг, чужая бумага; v0 из t+1; среднее объёма без дня t; окно 23; пол по всем строкам, сверху, не к строкам прогноза, не к цели опоры, в цель деревьев, в цель метрики; опора с валидационным / прогнозным годом; медиана; общий выбор по году Y / по чужому источнику; n_estimators; справки выпали) пойманы; «будущее не влияет» для T17l, T17p, T17o на реальной ячейке
EVIDENCE: `587 passed in 334 s` (явным списком файлов, OMP_NUM_THREADS=1, 05.12 03:46–03:52 при 12 боевых процессах; st12: cell 29, mutanty 31, real 7, otchet 7). ЗАКРЫТ

### G75. Прежние ключи кэша не тронуты
CHECK: `git status --short models_v2 tests | grep -v '^??'`
EXPECT: M — только `otchet_odnost.py` (строка `SPRAVKA`) и `tests/test_gl3v_xgbtik_st11_forms.py` (`==` → `>=`); ни одного из cell, windows, consts, grid, store, run, st2–st11 не изменено; тест `test_old_stage_keys_do_not_depend_on_new_modules`
EVIDENCE: см. итоговый `git status` в отчёте листа (05.12); `otchet_odnost.py` в `CODE_FILES` ни store, ни st11_stages не входит. ЗАКРЫТ

### G76. T17l_0, T17p_0, T17o_0 посчитаны (459 из 459), dev М17 против T16s_0
CHECK: `python3 -m models_v2.gl3v.xgbtik.st12_ocenka --stupen T17l_0,T17p_0,T17o_0,T16s_0`
EXPECT: T16s_0 exp = 0,3091 / 0,4120 / 0,5604, Т2а = 0,2838 / 0,3734 / 0,5012
EVIDENCE: T16s_0 совпала; exp h1 / h5 / h22: T17l_0 0,3110 / 0,4134 / 0,5621; T17p_0 0,3068 / 0,4069 / 0,5583; T17o_0 0,2995 / 0,4127 / 0,5619; Т2а: 0,2843 / 0,3737 / 0,5019; 0,2833 / 0,3713 / 0,5009; 0,2766 / 0,3739 / 0,5023 (05.12 03:36). ЗАКРЫТ

### G77. Цепочки T17x_5 → T12_17x (x = l, p, o) досчитаны (идут)
CHECK: `cat data/regen/gl3v/XGBTIK/PROGRESS_st12l.txt data/regen/gl3v/XGBTIK/PROGRESS_st12p.txt data/regen/gl3v/XGBTIK/PROGRESS_st12o.txt; grep -c ОШИБКА data/regen/gl3v/XGBTIK/logs/st12l.log data/regen/gl3v/XGBTIK/logs/st12p.log data/regen/gl3v/XGBTIK/logs/st12o.log`
EXPECT: по 459 из 459 у T17x_5 и T12_17x; ошибок 0
EVIDENCE: закрыт перепроверкой дирижёра 05.12 06:21 — T17l_5, T12_17l, T17p_5, T12_17p, T17o_5, T12_17o: по 459 из 459 ячеек; `grep -c ОШИБКА` в `st12l.log`, `st12p.log`, `st12o.log` = 0; ранее: (запуск 03:35, pid в `logs/st12l.pid`, `st12p.pid`, `st12o.pid`; к 03:45 — T17x_5 по 63 из 255 на 2017–2021, ошибок 0). ОТКРЫТ — идёт

## Лист Т-отчёт-2 (05.12, отчётные материалы под T12_17o · T2p; ячейки и ключи кэша не менялись)

### G78. Проект таблицы гиперпараметров и «Состав модели» описывают T12_17o (опора: 1, ln d0, ln w0, ln m0, sn0, v0; 25 входов; все 27 пар внутри диапазонов)
CHECK: `python3 -m models_v2.gl3v.xgbtik.tabl_run --write && python3 -m models_v2.gl3v.xgbtik.tabl_run --check`
EXPECT: «совпадает (4 файлов): версия T12_17o · T2p»; в md — «все значения внутри диапазонов таблицы 2.6: да (27 из 27», регрессоры sn0 и v0, строка «начальное приближение бустинга — линейная HAR своей бумаги», таблица коэффициентов с sn0 и v0
EVIDENCE: `записано 4 файлов: версия T12_17o · T2p`, затем `совпадает (4 файлов): версия T12_17o · T2p` (05.12); независимая сверка по json ячеек: h1 / якорь 2025, среднее (const, ln d0, ln w0, ln m0, sn0, v0) = −1,523 / 0,310 / 0,251 / 0,267 / 0,049 / 0,178 — как в таблице; точка 32 в 23 из 27 парах (h1 6 из 9, h5 9 из 9, h22 8 из 9), n_estimators = 500 в 27 из 27. ЗАКРЫТ

### G79. Генератор таблицы знает ступени st12 (опору читает из `st12_stages.BASE`) — тесты, мутанты
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_tabl_st12.py tests/test_gl3v_xgbtik_tabl_skaner.py -q`
EXPECT: passed; мутанты (порядок регрессоров, метка v0 = sn0, вариант меты не сверен с реестром) пойманы; сканер tabl_*.py: чисел результатов в тексте нет
EVIDENCE: `15 passed` (05.12). ЗАКРЫТ

### G80. OTCHET_TIK.md по X-013: «Результат», «Ход по кругам», строка T0, первые 30 пар, оговорки
CHECK: `OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.st12_otchet --svodka && python3 -m models_v2.gl3v.xgbtik.st12_otchet --svodka --check`
EXPECT: «сверка: 11 файлов совпали»; VYBOR.csv, VSE_PARY.csv, TIKERY.csv, PO_GODAM.csv и OBSHCHAYA.csv (кроме строк spravka_T0) — побайтно как до правки; krug_N/STUPENI.csv — без изменений
EVIDENCE: `попыток добавлено 0, повторных просмотров 386; записано 11 файлов`, затем `сверка: 11 файлов совпали` (05.12); `cmp` до/после: четыре csv без изменений, OBSHCHAYA — только три строки spravka_T0 (теперь шесть чисел и мера: B = 6,26 %); OTCHET_TIK.md 555 → 230 строк. Побочный эффект штатной команды: PROSMOTRY.csv +386 строк. ЗАКРЫТ

### G81. Тесты хода по кругам, строки T0, усечения списка пар, оговорок; фразы кругов — дословно из карточки
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_otchet3_krugi.py -q`
EXPECT: passed; мутанты (лучшая пара круга по всем кругам; круги в порядке открытия; список пар не усечён) пойманы; фраза карточки подменена — ловится сверкой с карточкой
EVIDENCE: `12 passed` (05.12; до правки строка T0 — «full и 2019 не открыты», тест `test_t0_row_six_numbers_and_measure` на ней падал). ЗАКРЫТ

### G82. s² с ddof = 1 проверено в каждой из ступеней st10 / st11 / st12 (замечание проверяющего, мутант B6)
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_s2_ddof.py -q`
EXPECT: passed; мутанты ddof = 0 и ddof = 2 в `cell._var`, ddof = 0 на месте вызова (нулевая, настроечная, итоговая ячейки, общая `_final`) пойманы именно расхождением s²
EVIDENCE: `18 passed` (05.12). ЗАКРЫТ

### G83. Все `tests/test_gl3v_xgbtik_*.py` зелёные; ключи кэша не тронуты
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest $(ls tests/test_gl3v_xgbtik_*.py) -q -p no:warnings | grep -E "passed|failed"; git status --short models_v2 tests | grep -v '^??'`
EXPECT: `627 passed`; M только otchet_svodka.py, otchet_svodka_csv.py, otchet_svodka_md.py, tabl_baza.py
EVIDENCE: `627 passed in 168.22s` (05.12); M — ровно эти четыре файла. ЗАКРЫТ

### G84. Сравнение XGBoost по тикерам (картина А) с HAR-J `K11.Jl15` на трёх горизонтах: входы воспроизведены, окна строгие, DM с HAC, Холм, таблицы по бумагам и годам, общая модель справочно
CHECK: `OMP_NUM_THREADS=1 python3 -W ignore -m models_v2.gl3v.xgbtik.sravn_run --check; OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_sravn_core.py tests/test_gl3v_xgbtik_sravn_mutanty.py tests/test_gl3v_xgbtik_sravn_run.py -q -p no:warnings`
EXPECT: самопроверка: sha256 HAR-J, М17 full HAR-J (0,488425 / 0,725221 / 0,882000), 2019 общего ряда (0,300424 / 0,406239 / 0,460999), XGBoost против VYBOR.csv, общая модель против S2 — «совпало»; тест 2019 отдельным прогоном — «не воспроизведено» (рядов нет); «сверка: файлы совпали»; `39 passed`, 13 мутантов пойманы
EVIDENCE: `сверка: файлы совпали` (код 0, `--check` ничего не пишет); 36 строк самопроверки: 33 «совпало», 3 «не воспроизведено» (отдельный тест 2019 на трёх h); `39 passed in 1.67s`; все `tests/test_gl3v_xgbtik_*.py` — `666 passed in 165.56s` (05.12). ЗАКРЫТ, кроме отдельного теста 2019 HAR-J: ABANDON: G84-T2019 рядов `K11.Jl15.T2019_h*.parquet` нет в ветке `gl3-v-harj` и в копии (2019 берётся из общего ряда full)

### G85. Вопрос о тесте 2019 HAR-J `K11.Jl15` закрыт по слову владельца (05.12): отдельного ряда по дням в ветке нет — сравнение 2019 оставлено по строкам общего ряда full с пометкой; уровни отдельного прогона — из сводного csv; G84-T2019 не переписан
CHECK: `OMP_NUM_THREADS=1 python3 -W ignore -m models_v2.gl3v.xgbtik.sravn_run --check; python3 -m pytest tests/test_gl3v_xgbtik_sravn_core.py tests/test_gl3v_xgbtik_sravn_mutanty.py tests/test_gl3v_xgbtik_sravn_run.py tests/test_gl3v_xgbtik_sravn_t2019.py -q -p no:warnings; grep -c "ряда отдельного прогона теста 2019 в ветке нет" docs/plany/xgb/tik/sravn_harj/SRAVNENIE.md; cat docs/plany/xgb/tik/sravn_harj/T2019_OTDELNYJ.csv | cut -d';' -f1-6`
EXPECT: «сверка: файлы совпали»; 36 строк самопроверки «совпало», «не воспроизведено» — 0 (три строки «тест 2019 отдельным прогоном» — «воспроизведено из сводного csv; ряда по дням нет»); `49 passed`, 4 новых мутанта пойманы; пометка в SRAVNENIE.md/.csv у окна 2019; М17 2019 HAR-J отдельным прогоном 0,300500 / 0,406838 / 0,464379, XGBoost 0,272433 / 0,386986 / 0,453486, бумаг лучше 15 / 14 / 12 из 17; числа остальных окон (SRAVNENIE, PO_BUMAGAM, PO_GODAM, STROKI) без изменений
EVIDENCE: установлено фактом: в `gl3-v-harj` нет ряда по дням теста 2019 (ни `ITOG2/`, ни `POD/K11/`, ни `data/`: файлов `K11.Jl15.T2019_h*.parquet` в дереве нет; README ряда ссылается на `data/regen/gl3v/HARJ/ITOG2/` — этого пути в ветке нет); есть сводные числа по 17 бумагам: `ITOG2/T2019.csv` (sha256 31506439…7027f, копия — `data/regen/gl3v/XGBTIK/harj/ITOG2_T2019.csv`) и раздел 4 `ITOG2/ITOG.md`. `--check`: «сверка: файлы совпали», 36 «совпало», 0 расхождений; `49 passed in 1.52s`; отношения М17 XGBoost / HAR-J отдельным прогоном: 90,66 % / 95,12 % / 97,65 % (разность −0,028067 / −0,019852 / −0,010893), без теста значимости; SRAVNENIE, SRAVNENIE_OBSHCHAYA (первые 16 столбцов), PO_BUMAGAM, PO_GODAM, STROKI побайтно как до правки (05.12). ЗАКРЫТ; G84-T2019 остаётся помеченным ABANDON, закрыт как вопрос словом владельца, не воспроизведением ряда

### G-X017-1. Лист Т-сверка-1 (блок X-017): списки задетых пар IRAO прочитаны, даты цели совпали с матрицей, второй список отличается тремя парами
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st13_excl.py -q -p no:warnings`
EXPECT: passed; PARY.csv — 69 пар IRAO (23 на h), PARY_5SKACHKOV.csv — 72 (24 на h), разность — (IRAO, 2015-02-19, h) на h1, h5, h22; `дата_цели` списка = tp{h} матрицы во всех строках обоих списков; цели после 31.12.2025 в списках нет
EVIDENCE: `8 passed` (05.12): реальные списки (копии `git show gl3-v-harj:docs/plany/harj/DEFEKT/…` в `data/regen/gl3v/XGBTIK/harj/`), расхождений дат цели 0 из 69 и 0 из 72. ЗАКРЫТ

### G-X017-2. Ячейки T17o_5d → T12_17o_d и T17o_5d5 → T12_17o_d5: пересчитано только там, где обучение изменилось; 16 бумаг побитно прежние
CHECK: `OMP_NUM_THREADS=1 python3 -W ignore -m models_v2.gl3v.xgbtik.st13_run --proverka; OMP_NUM_THREADS=1 python3 -W ignore -m models_v2.gl3v.xgbtik.st13_sverka --check`
EXPECT: пересчёт «чужих» ячеек кодом st13 побитно совпадает с копиями из T17o_5 / T12_17o; в SVERKA_IRAO.md: настройка пересчитана 27 из 459 (IRAO), итоговых 27 + бумаги 16 в парах (h, якорь) со сменой общей точки
EVIDENCE: `--proverka`: 5 из 5 «совпало побитно»; счёт: T17o_5d 27 пересчитано / 432 скопировано, T12_17o_d 59 / 400 (общая точка изменилась в 2 из 27 парах: h1 Y2024, h22 Y2017, (9, 500) → (32, 500)), то же у списка PARY5; 16 бумаг × 27: настройка (кривая и ŷ) 432 из 432 побитно, итог 400 из 432 (32 — пары со сменой точки); `сверка: 2 файлов совпали` (05.12). ЗАКРЫТ

### G-X017-3. Тесты st13 и все `tests/test_gl3v_xgbtik_*.py` зелёные; мутанты пойманы
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st13_*.py -q -p no:warnings; OMP_NUM_THREADS=1 python3 -m pytest $(ls tests/test_gl3v_xgbtik_*.py) -q -p no:warnings | grep -E "passed|failed"`
EXPECT: st13 — passed; девять мутантов (исключение и в валидации/прогнозе; по дате цели; не того горизонта; пары всех бумаг; s² с исключёнными строками; только настройка; только итог; опора итога и настройки с исключёнными строками) пойманы, пустой список даёт побитно T12_17o; весь список — без failed
EVIDENCE: st13 `34 passed`; весь список `710 passed in 286.04s` (05.12). Одна правка прежнего теста: `test_gl3v_xgbtik_st12_otchet.py` — ожидаемый состав SPRAVKA дополнен двумя именами сверки (следствие обязательной правки `otchet_odnost.SPRAVKA`). ЗАКРЫТ

### G-X017-4. Открытие full и 2019 (формы exp и T2p) штатной командой; в выбор картин ступени не входят
CHECK: `grep -c "T12_17o_d" docs/plany/xgb/tik/POPYTKI.csv; shasum -a 256 docs/plany/xgb/tik/svodka/VYBOR.csv`
EXPECT: 4 строки попыток (457–460); `svodka/VYBOR.csv` — sha256 5b48afe4…f47667, как до открытия
EVIDENCE: попытки 457–460 (T12_17o_d·exp/T2p, T12_17o_d5·exp/T2p), `st13_otchet --otkryt … --krug 5`; sha256 `svodka/VYBOR.csv` до и после `st13_otchet --svodka` — `5b48afe405a94dd548395d1d8801302fb2b3afcfdea68f57469bb14b94f47667` (побайтно; изменились только `VSE_PARY.csv` (+4 строки) и `OTCHET_TIK.md`). ЗАКРЫТ

### G-T18-1. Лист Т-ступени-14 (круг 6, запись «до счёта круга 6 (Т18)»): прежние модули не менялись; новые — `st14_*`; одна строка в `otchet_odnost.SPRAVKA`
CHECK: `git status --short models_v2 tests | grep -v "^??"; git diff --stat -- models_v2 tests | tail -1`
EXPECT: изменены только `models_v2/gl3v/xgbtik/otchet_odnost.py` и `tests/test_gl3v_xgbtik_st12_otchet.py` (ожидаемый состав SPRAVKA); прочее — новые файлы `st14_*`
EVIDENCE: ` M models_v2/gl3v/xgbtik/otchet_odnost.py`, ` M tests/test_gl3v_xgbtik_st12_otchet.py`; `2 files changed, 2 insertions(+), 2 deletions(-)` (05.12). ЗАКРЫТ

### G-T18-2. Тесты st14 и все `tests/test_gl3v_xgbtik_*.py` зелёные; мутанты пойманы
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st14_*.py -q -p no:warnings; OMP_NUM_THREADS=1 python3 -m pytest $(ls tests/test_gl3v_xgbtik_*.py) -q -p no:warnings | grep -E "passed|failed"`
EXPECT: st14 — passed; мутанты пойманы: границы по всем строкам вместо обучающих (итог и настройка), границы применены и к обучению, только верхняя / только нижняя граница, границы настройки для итоговой (и наоборот), строки прогноза / валидации не ограничены, опора с прогнозным / валидационным годом, отбор по моделям якоря Y вместо Y−1, все собственные признаки вместо отобранных, пол не применён вместе с границами, общий выбор по чужому источнику, c формы Т2с45 перепутано (0,54), s²-вал вместо s²-обуч, c к s, `--formy` без новой формы, сводка на десяти формах, справки выпали из SPRAVKA; при отсутствии строк вне границ T18g побитно равна T17o; «будущее не влияет» для T18gp12 на реальной ячейке; весь список — без failed
EVIDENCE: st14 `58 passed` (cell 14, mutanty 20, otchet 17, real 7); весь список `768 passed in 465.07s` (05.12, во время счёта цепочек). ЗАКРЫТ

### G-T18-3. Справки T18g_0, T18gp_0 пересчитаны на всех 459 ячейках; dev справок рядом с T17o_0
CHECK: `OMP_NUM_THREADS=1 python3 -W ignore -m models_v2.gl3v.xgbtik.st14_ocenka --stupen T18g_0,T18gp_0,T17o_0,T17p_0 | grep -E "exp |T2p |T2a |T2c45 " | grep M17`
EXPECT: T17o_0 воспроизведена (exp 0,2995 / 0,4127 / 0,5619; T2a 0,2766 / 0,3739 / 0,5023); T18g_0 на dev почти равна T17o_0 (границы задевают на 2017–2021 единицы строк); файл `OCENKA_dev_11form_T18g_0+T18gp_0+T17o_0+T17p_0.csv`
EVIDENCE: dev М17 (h1 / h5 / h22), exp: T18g_0 0,2995 / 0,4127 / 0,5619; T18gp_0 0,2976 / 0,4070 / 0,5597; T17o_0 0,2995 / 0,4127 / 0,5619 (как в записи листа 12); T2a: 0,2766 / 0,3739 / 0,5023; 0,2763 / 0,3715 / 0,5020; 0,2766 / 0,3739 / 0,5023; T2p: 0,2813 / 0,3815 / 0,5157; 0,2803 / 0,3776 / 0,5145; 0,2814 / 0,3815 / 0,5157; T2c45: 0,2765 / 0,3738 / 0,5026; 0,2761 / 0,3710 / 0,5022; 0,2766 / 0,3738 / 0,5027 (05.12). ЗАКРЫТ

### G-T18-4. Число строк прогноза, задетых границами v0 (строки, не метрика): по годам 2017–2025
CHECK: `python3 -W ignore -m models_v2.gl3v.xgbtik.st14_zadeto --stupen T18g_0 --write`
EXPECT: таблица по годам (сумма 17 бумаг × h1, h5, h22) из меты готовых ячеек T18g_0; ожидание карточки — почти все задетые строки в 2025
EVIDENCE: задето / строк прогноза (три горизонта вместе): 2017 51/12852; 2018 89/12954; 2019 5/12852; 2020 6/12750; 2021 12/13005; 2022 12/11916; 2023 30/12954; 2024 69/13044; 2025 1282/15673 (h1 441, h5 439, h22 402); из 1393 задетых строк 2022–2025 в 2025 — 1282; файл `data/regen/gl3v/XGBTIK/ZADETO_T18g_0.csv` (и `_T18gp_0`: числа те же); строки валидации (год Y−1, границы настройки) — в той же таблице (05.12). ЗАКРЫТ

### G-T18-5. Четыре цепочки в фоне (3 процесса × 1 поток): T18g, T18gp, T18g12, T18gp12 — ячейки T18x_5 и T12_18x, 459 из 459 у каждой ступени, ошибок 0
CHECK: `ls data/regen/gl3v/XGBTIK/cells/T18g_5 | grep -c json; grep -c ОШИБКА data/regen/gl3v/XGBTIK/logs/st14*.log; tail -n 1 data/regen/gl3v/XGBTIK/logs/st14*.log`
EXPECT: по 459 json у T18g_5, T12_18g, T18gp_5, T12_18gp, T18g12_5, T12_18g12, T18gp12_5, T12_18gp12; `ОШИБКА` — 0; в логах `КОНЕЦ`
EVIDENCE: запущено 05.12 13:03; перепроверено листом Т-отчёт-3 (05.12): json — T18g_5 459, T12_18g 459, T18gp_5 459, T12_18gp 459, T18g12_5 459, T12_18g12 459, T18gp12_5 459, T12_18gp12 459; `grep -c ОШИБКА logs/st14*.log` — 0 во всех четырёх; последняя строка каждого лога — `КОНЕЦ`. ЗАКРЫТ

### G-T18-6. Реестр единой команды `st14_otchet` знает все ступени POPYTKI.csv (сверка st13 включена); отказ ДО записи попыток при неизвестной ступени; круг 6 пересобран по записанным парам 461–482
CHECK: `OMP_NUM_THREADS=1 python3 -W ignore -m pytest tests/test_gl3v_xgbtik_st14_reestr.py -q; OMP_NUM_THREADS=1 python3 -W ignore -m models_v2.gl3v.xgbtik.st14_otchet --peresobrat --krug 6; python3 -W ignore -m models_v2.gl3v.xgbtik.st14_otchet --svodka; python3 -W ignore -m models_v2.gl3v.xgbtik.st14_otchet --svodka --check`
EXPECT: `8 passed` (до правки — 8 красных); «попыток добавлено 0», в `krug_6/` 6 файлов, POPYTKI.csv побайтно прежний (482 попытки), сводка — «сверка: 12 файлов совпали»; ключи кэша не тронуты (изменены только `st14_otchet.py` и `otchet_run.py`, ни один не входит в `CODE_FILES`)
EVIDENCE: `8 passed` (до правки 8 failed/error: KeyError T12_17o_d; мутанты — убран st13 из регистратора, убрана пометка «сверка…», убран предохранитель в `otkryt` — пойманы); `--peresobrat --krug 6`: «попыток добавлено 0, повторных просмотров 482; записано 6 файлов»; sha256 POPYTKI.csv до и после — совпал; `--svodka`: «записано 12 файлов», `--svodka --check`: «сверка: 12 файлов совпали» (05.12). Причина: обёртка st14 не регистрировала ступени st13 (`T12_17o_d`, `T12_17o_d5`, круг 5, записаны командой `st13_otchet`); предохранитель «ступень неизвестна» был только в сводке (`otchet_svodka.state`), а `otkryt` проверял готовность лишь названных в команде ступеней и писал попытки до `build`. Остаток: `--check --krug 6` после `--svodka` расходится в одной строке OTCHET_KRUG_6.md (счётчик повторных просмотров: сводка штатно дописывает 482 строки в PROSMOTRY.csv) — пересборка `--peresobrat` после сводки это выравнивает; `tabl_run` на новом VYBOR.csv (картина А/Б теперь на T12_18gp12 / T12_18g12) падает: `tabl_baza` не описывает состав опоры T12_18* (3 теста tabl_real красные; вне владения)

### G-T19-1. Лист Т-отчёт-3 (блок X-019): ключи кэша ячеек не тронуты; изменены только генераторы и тесты своего владения
CHECK: `git status --short models_v2 tests | grep -v "^??"; git status --short models_v2 tests | grep "^??"`
EXPECT: изменены (M) только `otchet_krugi.py`, `otchet_svodka.py`, `otchet_svodka_md.py`, `sravn_data.py`, `tabl_baza.py`, `tabl_cfg.py`, `tabl_model.py`, `tabl_run.py` и один существующий тест `test_gl3v_xgbtik_otchet3_krugi.py`; новые — `otchet_x019.py`, `tabl_otbor.py` и тесты; ни один из файлов `store.CODE_FILES` (cell, windows, consts, grid) и `st*_{har,stages,cell,run,pick,queue,excl}` не изменён
EVIDENCE: (05.12) M: `otchet_krugi.py`, `otchet_svodka.py`, `otchet_svodka_md.py`, `sravn_data.py`, `tabl_baza.py`, `tabl_cfg.py`, `tabl_model.py`, `tabl_run.py`, `tests/test_gl3v_xgbtik_otchet3_krugi.py`; ??: `otchet_x019.py`, `tabl_otbor.py`, `tests/test_gl3v_xgbtik_{otchet4_x019,sravn_reestr,tabl_st14,tabl_st14_real}.py`. ЗАКРЫТ

### G-T19-2. Красные тесты `tabl_real` (1 failed, 2 error: «состав опоры ступени T12_18gp12 не описан в tabl_baza») зелёные; тест на состав описания падал до правки
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_tabl_*.py -q -p no:warnings`
EXPECT: до правки — `1 failed, 2 errors` в `tabl_real`; после — все зелёные, включая новые `tabl_st14` (опора, пол, границы v0, 12 + w0 + m0 / 23 + 2, таблица признаков по якорям, форма T2c30, 7 отказов правила отбора, 10 мутантов) и `tabl_st14_real` (независимый пересчёт отбора по файлам total_gain)
EVIDENCE: до правки (начало листа, 05.12): `1 failed, 60 passed, 2 errors`; после: `79 passed` (в том числе tabl_real 3, tabl_st14 13, tabl_st14_real 3). Мутанты пойманы: счёт без якоря 2017, флаг отбора перевёрнут, длина набора не проверяется, добавка w0 / m0 не проверяется, набор бумаг не сверяется, правило первого якоря, опора без v0, пометка о границах v0 выпала, отбор не описан, вариант меты не сверяется. ЗАКРЫТ

### G-T19-3. Таблица гиперпараметров и состав модели для картины А (T12_18gp12 · T2c30): все 27 пар (h, якорь) внутри диапазонов; строка «начальное приближение бустинга — линейная HAR своей бумаги»; таблица отбора признаков по якорям
CHECK: `OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.tabl_run --write; OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.tabl_run --check; grep -c "внутри диапазонов таблицы 2.6: да\*\* (27 из 27" docs/plany/xgb/tik/tabl/TABL_GIPERPARAMETRY_TIK.md`
EXPECT: «записано 5 файлов: версия T12_18gp12 · T2c30», «совпадает (5 файлов)»; `1`
EVIDENCE: «записано 5 файлов: версия T12_18gp12 · T2c30»; «совпадает (5 файлов): версия T12_18gp12 · T2c30»; grep — 1. Общая точка (точка 32 `SETKA_T5.csv`, самая регуляризованная) — в 26 из 27 пар (h1 9, h5 9, h22 8); n_estimators = 500 — в 27 из 27; опора: 1, ln d0, ln w0, ln m0, sn0, v0; пол — 1-й процентиль RV обучающих строк; границы v0 по обучению; входы деревьев 14 = 12 отобранных + w0 + m0 (якорь 2017 — 23 + 2 = 25); форма `T2c30`: exp(ŷ + 0.3·s²). ЗАКРЫТ

### G-T19-4. Сравнение с HAR-J K11.Jl15 пересобрано под версию картины А из VYBOR.csv (T12_18gp12 · T2c30); версия не зашита
CHECK: `OMP_NUM_THREADS=1 python3 -W ignore -m models_v2.gl3v.xgbtik.sravn_run --check 2>/dev/null | tail -1; OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_sravn_*.py -q -p no:warnings`
EXPECT: до правки — `KeyError: 'T12_18gp12'` (реестр круга 5 в `sravn_data.load_xgb`); после — «сверка: файлы совпали», тесты зелёные (новые `sravn_reestr`: свежий процесс читает версию картины А, реестр знает все пары POPYTKI.csv; мутант «регистрация круга 5» пойман)
EVIDENCE: до правки `--check` падал `KeyError: 'T12_18gp12'` (`ocenka.py:29`); после `--write` (9 файлов) и `--check`: «сверка: файлы совпали»; самопроверка — все строки «совпало» (XGBoost M17 dev / full / 2019 против VYBOR.csv, HAR-J sha256 и числа, общая модель против S2_*.csv). Сверка IRAO: `st13_sverka --check` — «сверка: 2 файлов совпали». ЗАКРЫТ

### G-T19-5. OTCHET_TIK.md: в начале раздела «Результат» узкие таблицы (строка не шире 60 знаков): шесть чисел «цель | было | стало | откл.», общая модель, попыток / повторных просмотров full; «Ход по кругам» — узкая таблица с кругом 6, полная — `svodka/KRUGI.csv`
CHECK: `OMP_NUM_THREADS=1 python3 -W ignore -m models_v2.gl3v.xgbtik.st14_otchet --svodka; OMP_NUM_THREADS=1 python3 -W ignore -m models_v2.gl3v.xgbtik.st14_otchet --svodka --check; perl -CSD -ne 'chomp; last if /^## 3\./; $m=length($_) if /^\|/ && length($_)>$m; END{print "max: $m\n"}' docs/plany/xgb/tik/OTCHET_TIK.md` (длина — в символах; `awk length` считает байты и даёт ложные срабатывания)
EXPECT: «попыток добавлено 0, повторных просмотров 526; записано 13 файлов»; «сверка: 13 файлов совпали»; `max` не больше 60 для разделов 1–2 (широкие таблицы начинаются в разделе 4; тест `otchet4_x019`)
EVIDENCE: «попыток добавлено 0, повторных просмотров 526; записано 13 файлов»; «сверка: 13 файлов совпали»; `max: 52` (самая широкая строка — «попыток / повторных просмотров full | 526 / 5301»); тесты `otchet4_x019` — `14 passed` (известный ответ по числам X-019, отказ на строке шире 60, остановка при B = 0,04 % не достигнута, запас со знаком, сквозная проверка на синтетической сводке; 6 мутантов пойманы), `otchet3_krugi` — `12 passed` (полная таблица кругов читается из `KRUGI.csv`, узкая сверяется с ней). ЗАКРЫТ

### G-T19-6. Прежние числа не изменились: `svodka/{VYBOR,VSE_PARY,TIKERY,PO_GODAM,OBSHCHAYA}.csv` и `POPYTKI.csv` побайтно прежние; PROSMOTRY.csv только дополнен
CHECK: `sha256sum` этих шести файлов до и после; `wc -l docs/plany/xgb/tik/PROSMOTRY.csv`
EXPECT: sha256 совпали; PROSMOTRY.csv +526 строк (штатная запись `--svodka`: каждая пара — повторный просмотр)
EVIDENCE: VYBOR d3e5c332…, VSE_PARY a5c9f0ce…, TIKERY d9956645…, PO_GODAM 073a1419…, OBSHCHAYA 072c7c39…, POPYTKI c63d28c8… — до и после одинаковы (`sha256sum -c`: OK ×6); PROSMOTRY.csv 4776 → 5302 строк. ЗАКРЫТ

### G-T19-7. Все `tests/test_gl3v_xgbtik_*.py` явным списком зелёные
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest $(ls tests/test_gl3v_xgbtik_*.py | head -34) -q -p no:warnings; OMP_NUM_THREADS=1 python3 -m pytest $(ls tests/test_gl3v_xgbtik_*.py | tail -45) -q -p no:warnings`
EXPECT: 79 файлов, ни одного failed
EVIDENCE: `358 passed` (34 файла) и `451 passed` (45 файлов) — всего 809 passed, 79 файлов (05.12). ЗАКРЫТ

### G-T19-8. Замечания VERIFY_TIK_T18 п. 8: M6 (цель оценки опоры без пола) и M10 (ddof = 0 в s², ступени st14) ловятся тестами; боевой код не менялся
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st14_pol_cel.py tests/test_gl3v_xgbtik_s2_ddof.py -q -p no:warnings; git status --short models_v2/gl3v/xgbtik` (владение этого гейта — только тесты; в каталоге уже были чужие правки отчётной части, этим гейтом не затронуты); все `tests/test_gl3v_xgbtik_*.py` явным списком (`head -40` и `tail -n +41`)
EXPECT: оба файла зелёные; мутант «цель оценки без пола» (`st14_har`, `st12_har`) роняет тест (значения, не исключение); `FAMILIES` содержит st14; 80 файлов, ни одного failed
EVIDENCE: `st14_pol_cel` 16 passed, `s2_ddof` 24 passed; ручная проверка разницы на мутантах (gp, итоговая ячейка): без пола в цели |Δŷ| 1,04, |Δкоэф| 1,40; цель деревьев с полом |Δŷ| 0,21; цель метрики с полом ΔQLIKE −0,39; все 80 файлов: 402 passed (40 файлов) + 429 passed (40 файлов) = 831 passed, 0 failed (05.12). ЗАКРЫТ
