# GATES — В20-H5L: h5 — gamma (H5-63), цель Bg (H5-62), TR (H5-64); kodir, 05.12.2026 (записан до первого обучения кандидата, 15:2x MSK; EVIDENCE — 15:34–15:45 по `date`)

Все команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; `R=/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`; пакет `python3 -W ignore -m models_v2.gl3v.lgbm_h5l --data-root $R <режим>`. `--gate` не запускается (в CLI — отказ rc 2). Потоков LightGBM 2, процессов ≤ 3. Обучения — `--fit ID --budget 8` (≤ 10 минут, возобновление).

## G0 — карточки H5-62, H5-63, H5-64 и PORYADOK зарегистрированы (sha256, время) до первого обучения кандидата; файлы не менялись
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5l --data-root $R --check-order
EXPECT: «order: OK», rc 0
EVIDENCE: «order: OK», rc 0 (до обучений 15:34 и после 15:37). Регистрация 15:25:54 (`REGISTR.md`); первое обучение кандидата — запуск 15:35:11, первый файл 15:35:15 (H5-64 seed 42, год 2017); последний файл 15:37:08.

## G1 — только t⁺ ≤ 31.12.2021: отказ в коде на строке t⁺ 2022-01-03; конец окон цели не позже границы dev
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5l --data-root $R --check-guard
EXPECT: «guard: OK», rc 0
EVIDENCE: «guard: max t⁺ в парах 2021-12-30, max дата 2021-12-23; guard: OK», rc 0.

## G2 — первая строка счёта: ряды B0 / B0X (импорт) дают М17 dev GF175 0,3693627562 и H5-7.SREZ 0,361472 (± 5e-7); обёртка листа воспроизводит шаги B0 (якорь 2019, зерно 42) и B0X (якорь 2017, зерно 42) побитно (max |Δ ln f| ≤ 1e-9)
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5l --data-root $R --known
EXPECT: «known: DONE», rc 0
EVIDENCE: «М17 dev GF175 0.3693627562 (ref 0.3693627562); H5-7 0.361472 (ref 0.361472); обёртка B0W против B0: max |Δ ln f| = 0.0; B0XW против B0X: 0.0; known: DONE», rc 0 (Δ = 0).

## G3 — эффект исключения IRAO на базе (B0X к H5-7.SREZ) посчитан числом
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5l --data-root $R --check-base
EXPECT: «base: OK», строка с эффектом, rc 0
EVIDENCE: «B0X (исключено пар по шагам [23 ×9]) М17 dev КЛ1 0.369272, срез 0.361482; эффект к H5-7.SREZ −0.0026 %; эффект КЛ1 к GF175 +0.0244 %; base: OK», rc 0.

## G4 — судья на своём B0 воспроизводит числа круга 2 (+2,14 %, 4 года, 11 бумаг, p DM 0,0068; допуск 0,005 п. п.)
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5l --data-root $R --check-judge
EXPECT: «judge: OK», rc 0
EVIDENCE: «эффект 2.136 %, лет 4, бумаг 11, p DM 0.0068 расхождения: нет; judge: OK», rc 0.

## G5 — все обучения готовы: H5-62, H5-62.C, H5-63, H5-63.L (по 9 шагов), H5-64, H5-64.C (по 15 шагов); 66 моделей; ключи Д5 текущие
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5l --data-root $R --status
EXPECT: «всего моделей бустинга 66 из 66, устаревших 0», rc 0
EVIDENCE: «всего моделей бустинга 66 из 66, устаревших 0», rc 0; обучение 38–74 с на конфигурацию (потоков 2), 15:35:11–15:37:08.

## G6 — вердикт по (i)–(vii) для 8 строк приёма посчитан, таблицы записаны, пересборка `--check` совпадает; чтения только разрешённые
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5l --data-root $R --judge && python3 -W ignore -m models_v2.gl3v.lgbm_h5l --data-root $R --check && python3 -W ignore -m models_v2.gl3v.lgbm_h5l --data-root $R --check-reads
EXPECT: «check: OK», «reads: … OK», rc 0
EVIDENCE: «check: OK», «reads: чтений 1; OK», rc 0. Все 8 строк — отказ по (i)–(vii); принятых нет. Таблицы — `tablitsy/` (STUPENI, KONTROLI, BAZY, BUMAGI, GODY_RISK, SLOZHNOST, READS). `--judge` запускался дважды: второй раз после добавления справочного столбца «эффект без 2020 года» (в вердикт не входит), числа вердиктов те же.

## G7 — тест 2019: код протокола на своём B0 даёт 0,404545 / 0,386889; у непринятых тест не считается (отказ в коде); у принятой — посчитан
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5l --data-root $R --check-t19 && python3 -W ignore -m models_v2.gl3v.lgbm_h5l --data-root $R --t19
EXPECT: «t19: OK», rc 0; у принятой — число против планки 0,3794; у непринятых — «принятых строк нет — тест 2019 не считался»
EVIDENCE: «GF175 0.404545 (ref 0.404545), H5-7 0.386889 (ref 0.386889), max |Δ ln f| к t19 0; t19: OK», rc 0; `--t19`: «принятых строк нет — тест 2019 не считался», rc 0 (отказ непринятой строки в коде — внутри `--check-t19` и тест `test_t19_refuses_unaccepted_row_without_reading_series`).

## G8 — что принятая строка делает на 85 строках хвоста и на MTLR — описательно; если принятых нет — «описание не требуется»
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5l --data-root $R --tail
EXPECT: rc 0
EVIDENCE: «tail: принятых строк нет — описание не требуется», rc 0.

## G9 — тесты на синтетике и мутанты: цель Bg (известный ответ вручную), закрытие по t+7 (мутант «по t+5»), TR по t⁺ (мутант «по дате»), gamma (калибровка по среднему, исключение IRAO), L2-контроль, без КЛ1, ансамбль, ключ Д5, возобновление, порядок, граница dev, CLI
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h5l.py -q
EXPECT: passed, 0 failed
EVIDENCE: 23 passed, rc 0 (CPU ≈ 7 с, стена 52–80 с из-за загрузки машины; хук остановки с лимитом 60 с может снять процесс — известно). Мутации: закрытие по t+5 (`target.window_rows` подменён → `train_rows` падает на утверждении), TR по дате (`tr_problems` ≠ []), потеря закрытых пар TR (ловится), окно не смешивает бумаги, gamma без исключения IRAO (прогноз меняется > 0,02 по ln, с исключением ряд = ряду без выброса побитно), ключ Д5 при подмене входа (`load_raw` отказывает), `--gate` (rc 2), порядок регистрации.

## G10 — существующие пакеты, их тесты и VOROTA.csv не изменены; `git add` не делался
CHECK: git status --short -- models_v2/gl3v/lgbm_h5a models_v2/gl3v/lgbm_h5b models_v2/gl3v/lgbm_h5c models_v2/gl3v/lgbm_h5t models_v2/gl3v/lgbm_h5v models_v2/gl3v/lgbm_h22bag models_v2/gl3v/lgbm_h22bagf models_v2/gl3v/lgbm_h22m tests/test_gl3v_lgbm_vorota_sha.py docs/plany/lgbm/VOROTA.csv
EXPECT: пусто
EVIDENCE: пусто (15:40), rc 0.

## G11 — готовность принятой ступени к воротам full названа (правило: не хуже H5-7.SREZ 0,620229); если принятых нет — «не применимо»
CHECK: РУЧНОЙ — ряд full требует файлов окна после 2021 и инструмента ворот, которых у ступени нет; формулировка — в отчёте
EXPECT: строка в OTCHET_V20_H5L.md
EVIDENCE: принятых нет — «не применимо», сказано в отчёте разд. 6.

## G12 — отчёт OTCHET_V20_H5L.md: числа из файлов и команд, время регистрации и первого обучения, число обучений, сложность, честная оценка
CHECK: РУЧНОЙ — числа сверяются чтением таблиц `tablitsy/` после `--check`
EXPECT: файл существует, числа сверены
EVIDENCE: файл записан; числа сверены с `tablitsy/STUPENI.csv`, `KONTROLI.csv`, `BAZY.csv`, `GODY_RISK.csv`, `SLOZHNOST.csv` (чтением после `--check: OK`).

## Реестр
закрыто 13 из 13; ABANDON: 0; pending: 0 (G11 и G12 — ручные, формулировки в отчёте)
