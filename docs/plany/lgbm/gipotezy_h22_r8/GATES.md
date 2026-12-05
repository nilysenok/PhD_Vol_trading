# GATES — лист В15-H22H (LightGBM h22: рычаг 2 — начальное приближение от линейной HAR своей бумаги; только dev), kodir, 05.12.2026

Все команды — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; `R = /Users/nilysenok/Developer/PhD_Vol_trading_gl3v` (`--data-root`). Файл записан до карточек, кода и обучений (все EVIDENCE были `pending`); заполнен выводом прогонов 05.12.2026 11:21–11:35 (по `date`). Формулировки гейтов и EXPECT не менялись.

## G1 — карточки H22-45…48 записаны со всеми полями и зарегистрированы (sha256, время по `date`) до первого обучения кандидата
CHECK: `python3 -W ignore -m models_v2.gl3v.lgbm_h22h --check-cards`
EXPECT: `cards: OK` (sha карточек = REGISTR.md; время регистрации раньше mtime любого ряда в `data/regen/gl3v_lgbm/h22h/`)
EVIDENCE: `cards: OK`, rc 0. Регистрация 11:14:26 MSK; первый ряд (F3x seed 42, 2017) записан 11:21:35; код `lgbm_h22h` написан после регистрации

## G2 — первая строка счёта: база ENS.K воспроизведена (М17 dev 0,434424)
CHECK: `python3 -W ignore -m models_v2.gl3v.lgbm_h22h --data-root R --base`
EXPECT: `М17 dev ENS.K 0.434424`, допуск 5·10⁻⁷ (объявлен до счёта), max |Δ ln F| к сохранённому dev-ряду `H22-11.ENS.K.h22.dev.parquet` = 0
EVIDENCE: `base: М17 dev ENS.K 0.434424 (сохранённый ряд 0.434424; в задании 0.434424, допуск 5e-07); max |Δ ln F| 0.0e+00; строк 21097; max t⁺ 2021-12-30` / `base: DONE`, rc 0

## G3 — список задетых пар IRAO (23 пары h22) совпадает с независимым пересчётом по правилу PRAVILO.md из панели
CHECK: `python3 -W ignore -m models_v2.gl3v.lgbm_h22h --data-root R --pary`
EXPECT: `pary: 23 = 23, совпали`; sha256 PARY.csv = e8336ce71a63ca6b4d9afa254e90d628eb0030cf5c8edeb2b145bf7f43f95784
EVIDENCE: `pary: правило 23, список 23, в панели пар h22 23; совпали; sha PARY.csv e8336ce71a63ca6b`, rc 0 (sha проверяется в `har.read_pary`, расхождение — отказ)

## G4 — известный ответ обучения: код без исключения и без опоры воспроизводит сохранённые ряды NOES (F3) и M22 (MON) побитно на шагах 2017 и 2021, зерно 42
CHECK: `python3 -W ignore -m models_v2.gl3v.lgbm_h22h --data-root R --known`
EXPECT: `max |Δ ln F| = 0.0` для четырёх проверок; не сошлось — стоп
EVIDENCE: четыре строки `known: F3k0 / MONk0 год 2017 / 2021 … max |Δ ln F| = 0.0, побитно: True`; `known: DONE`, rc 0 (прогон один раз, до запуска обучений рядов; 4 обучения)

## G5 — HAR-опора: МНК по закрытым парам бумаги PIT, исключение пар, запасное значение; тесты на синтетике с известным ответом и мутанты ловятся
CHECK: `python3 -m pytest -q tests/test_gl3v_lgbm_h22h.py`
EXPECT: все тесты passed; мутанты (оценка по строкам теста; без исключения пар; init_score не прибавлен к прогнозу; чужая бумага вместо своей в «своей» опоре; год Y−1 в обучении) — `MUTANT-CAUGHT`
EVIDENCE: `14 passed` в `tests/test_gl3v_lgbm_h22h.py` (вместе с `test_gl3v_lgbm_vorota_sha.py` — `30 passed`); `MUTANT-CAUGHT`: МНК по строкам теста; пары не исключены из МНК; init_score не передан в обучение; год Y−1 в обучении; контроль ≥ ½ эффекта; подмена входа даёт промах кэша; правка карточки и ряд раньше регистрации. Мутант «чужая бумага вместо своей» проверяется тестом `test_foreign_support_is_neighbor_and_missing_falls_back` (опора чужой бумаги ≠ своей, равна опоре соседа на ту же дату); rc 0

## G6 — обучения: 9 рядов × 15 шагов (5 шагов × 3 зерна) = 135 обучений готовы с текущим ключом
CHECK: `python3 -W ignore -m models_v2.gl3v.lgbm_h22h --data-root R --status`
EXPECT: по каждому из девяти рядов `done 15/15`, `stale 0`
EVIDENCE: F3x, MONx, Fa, Mb, Fc, Fa_f, Mb_f, Fc_f, Fa_c — `'done': '15/15', 'stale_files': 0` у всех девяти (wall_s 159…201), rc 0

## G7 — таблица: строки ENS.K, ENS.Kx, HAR, ступени (сама / членом), контроли; вердикты R2 (а)–(ж); K1-строка не считается без решения (дивидендные данные запрещены напоминанием листа)
CHECK: `python3 -W ignore -m models_v2.gl3v.lgbm_h22h --data-root R --table`, затем `--check`
EXPECT: таблицы записаны; `check: OK`; первая строка таблицы — ENS.K 0.434424; вложение: вес 0 даёт ENS.K побитно
EVIDENCE: `--table` записал `H22H_DEV.csv/.md`, `H22H_VERDICT.csv`, `H22H_META.csv`, `H22H_READ.csv` и 32 ряда; `--check` → `check: OK`; первая строка `ENS.K (воспроизведение) 0.434424`; `--nest` → `max |Δ| вес 0 → ENS.K = 0.0, M17 0.434424`; принятые ступени: `{'H22-45': False, 'H22-46': False, 'H22-47': False, 'H22-48': False}`; rc 0

## G8 — не читались и не запускались запрещённое: full, `*.full.*`, `_add_`, VOROTA_REZULTAT, itog, srav, строки ≥ 2026-03-02, `--gate`; запись только во владение
CHECK: `python3 -W ignore -m models_v2.gl3v.lgbm_h22h --data-root R --check` (список прочитанных файлов `H22H_READ.csv` против запретов) и `git status --short` (только пути владения)
EXPECT: в `H22H_READ.csv` нет запрещённых имён; `max t⁺ ≤ 2021-12-30`; `git status` — только `models_v2/gl3v/lgbm_h22h/`, `tests/test_gl3v_lgbm_h22h.py`, `docs/plany/lgbm/gipotezy_h22_r8/`, `data/regen/gl3v_lgbm/h22h/` (и ранее существовавшие чужие `??`)
EVIDENCE: `check: OK` (запрещённые имена и `t⁺ > 2021-12-30` проверяются внутри `--check`); в `H22H_READ.csv` 12 файлов (features_all, features_pit_v3, NOES / M22 / F3 dev, календари, kalendar_pit, PARY.csv — только чтение); `git status --short -- models_v2 tests docs/plany/lgbm/VOROTA.csv` — новые `??` только мои и других листов (`lgbm_h22t`, `lgbm_h5c`, `lgbm_s0`), изменённых (` M`) файлов нет

## G9 — существующие пакеты и тест sha ворот не затронуты
CHECK: `python3 -m pytest -q tests/test_gl3v_lgbm_vorota_sha.py` и `git status --short -- models_v2 tests docs/plany/lgbm/VOROTA.csv`
EXPECT: passed; изменений вне своих путей нет
EVIDENCE: `30 passed` (вместе с тестами листа), в `git status` нет ` M` файлов; `VOROTA.csv` и закрытые пакеты не менялись

## G10 — отчёт `OTCHET_V15_H22H.md`: все числа из таблиц листа, ответ ≤ 500 слов
CHECK: `wc -w docs/plany/lgbm/gipotezy_h22_r8/OTCHET_V15_H22H.md` и сверка чисел с `H22H_DEV.csv`
EXPECT: файл есть; числа совпадают с таблицей
EVIDENCE: файл записан; числа таблицы ступеней и строк ENS.Kx / HAR / справка-x сверены с `H22H_DEV.csv` (источник — вывод `--table` и чтение csv); итоговый ответ дирижёру ≤ 500 слов

## ABANDON (только с причиной; гейт не удалять и не переписывать)
(пусто)

## Реестр
закрыто 10 из 10; ABANDON: 0; pending: 0
