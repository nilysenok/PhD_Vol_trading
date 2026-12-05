# GATES — В13-T19K, тест 2019 отдельным прогоном для H22-11.ENS.K и H22-18.ENSK1.K (календарь «как известно на d»), kodir, 05.12.2026 (написан до кода и счёта; mtime файла 02:49:42 MSK при первой записи; в первой записи время «02:55» было вписано на глаз — ошибка, поправлено по mtime)

Протокол — `RAZVEDKA.md`, `RAZVEDKA_V10.md`, `T19.md`: обучение t⁺ ≤ 2017-12-31, валидация 2018, всё оцениваемое заморожено на 2018-12-31, тест — все пары с d в 2019 году (4 284). Новых обучений нет: ряды `data/regen/gl3v_lgbm/t19/h22.t19.s{42,43,44}.parquet` и сохранённые dev-ряды переиспользуются. Новый код — `models_v2/gl3v/lgbm_t19/pitk.py` (календарь и счёт), `t19k.py` и `t19k_md.py` (таблицы).

## G1 — известный ответ: тот же код со СТАРЫМ календарём даёт прежние числа T19 побитно
CHECK: `python3 -m models_v2.gl3v.lgbm_t19.t19k` (строки G1 в `T19K_CHECKS.csv`: М17 frozen / unfrozen сравнены с `T19.csv` по 9 знакам, по бумагам — с `T19_BY_TICKER.csv`)
EXPECT: ENS 0.411600 / 0.413114, ENSK1 0.392764 / 0.393815; max |Δ| по бумагам = 0.0; ok = да
EVIDENCE: rc 0 (05.12 02:55, прогон 25 с). ENS: 0.411599769 = T19.csv 0.411599769, по бумагам max |Δ| 0.0; размороженный 0.413113839 = T19.csv. ENSK1: 0.392764427 = 0.392764427, по бумагам 0.0; размороженный 0.393814887 = T19.csv. Все четыре ok = да. (Чтение T19_BY_TICKER.csv — `float_precision="round_trip"`: быстрый разбор pandas по умолчанию давал сдвиг в 1 ulp — моя первая ошибка сверки, найдена и поправлена.) ЗАКРЫТ.

## G2 — размороженный протокол с новым календарём воспроизводит dev-ряды `.K` на строках 2019 года (известный ответ)
CHECK: `python3 -m models_v2.gl3v.lgbm_t19.t19k` (строки G2 в `T19K_CHECKS.csv`)
EXPECT: max |Δ ln F| = 0.0 по обеим версиям; против открытого full-ряда (только d в 2019) — число печатается
EVIDENCE: `T19K_CHECKS.csv`: H22-11.ENS.K и H22-18.ENSK1.K против dev-ряда `.K` — 0.0 на 12 886 строках кадра 2017–2019; против открытого full-ряда (d в 2019) — 0.0 на 4 284 строках. Независимо: `docs/plany/lgbm/vorota/H22-11.ENS.K/DEV_RAZLOZHENIE.csv`, строка 2019: 0 изменённых строк, М17 0.4131138391853906 прежний = исправленный. ЗАКРЫТ.

## G3 — строк теста 4 284; в памяти нет строк с датой > 2019-12-30 (календарь PIT — предикат даты при чтении; цель ≤ 2020-02-10 только date/ticker/rv); `.full` читается только с фильтром d в 2019
CHECK: `python3 -m models_v2.gl3v.lgbm_t19.t19k` (проверки G3 в `T19K_CHECKS.csv`) и `python3 -m pytest tests/test_gl3v_lgbm_t19k.py -q`
EXPECT: n = 4284 у каждой версии; нарушений журнала чтений 0; тест предиката календаря зелёный
EVIDENCE: `T19K_CHECKS.csv`: строк теста 4284 = строк открытого ряда 2019 у обеих версий; журнал (49 записей, `T19K_READS.jsonl`) — `cut.reads_problems` = пусто. `pytest tests/test_gl3v_lgbm_t19k.py` → 9 passed (в том числе `test_pit_reader_predicate_and_visible_from`, `test_pit_reader_refuses_row_after_limit_in_memory` — мутант «предикат снят» ловится, `test_open_full_reader_returns_only_2019_rows` — строки 2020 и ≥ 2026-03-02 не читаются). Оговорка: sha256 файла календаря считается по байтам всего файла (строки позже 2019 только в хэш, не в таблицу). ЗАКРЫТ.

## G4 — заморозка: слои и коэффициенты календаря оцениваются по парам t⁺ ≤ 2018-12-31 (тот же `calib.frozen_pairs` / `freeze_matrix`, не правятся)
CHECK: `git diff --stat -- models_v2/gl3v/lgbm_t19/calib.py models_v2/gl3v/lgbm_t19/h22.py models_v2/gl3v/lgbm_t19/cut.py models_v2/gl3v/lgbm_t19/k1.py` и `python3 -m pytest tests/test_gl3v_lgbm_t19.py tests/test_gl3v_lgbm_t19_full.py -q`
EXPECT: diff пуст; существующие тесты зелёные
EVIDENCE: `git diff --stat` по четырём файлам — пусто (0 строк); `pytest tests/test_gl3v_lgbm_t19.py tests/test_gl3v_lgbm_t19_full.py -q` → 44 passed. Заморозка — `h22.Env(freeze=True)` без правки. ЗАКРЫТ.

## G5 — таблица: `T19K.csv` + раздел в `T19.md` (прежние строки не тронуты); по бумагам; разложение 2019 года (дата цели / поправка / K1 против старого календаря)
CHECK: `python3 -m models_v2.gl3v.lgbm_t19.t19k && test -s docs/plany/lgbm/t19/T19K.csv && git diff --numstat -- docs/plany/lgbm/t19/T19.md` (T19.md отслеживается; сверка префикса — python `new.startswith(копия до правки)`, не `cmp`)
EXPECT: T19K.csv — строки h22 `.K` (+ справочные h1/h5 из T19.csv без пересчёта); `T19K_KAL_FLAGS.csv`; префикс T19.md побайтно прежний
EVIDENCE: rc 0; `T19K.csv` 9 строк (2 h22 `.K` + 7 прежних h1/h5), `T19K_BY_TICKER.csv`, `T19K_KAL_FLAGS.csv` (по годам 2017–2019 на версию); `git diff --numstat` T19.md: только добавления (в сумме 36 строк при первом дописывании, повторный прогон заменяет только раздел); `new.startswith(original)` = True (6375 байт прежних неизменны). ЗАКРЫТ.

## G6 — тесты на синтетике + мутант «календарь знает расписание, объявленное после d» ловится
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_t19k.py -q`
EXPECT: N passed; мутант: то же утверждение падает на подменённом читателе (внутри теста `pytest.raises`)
EVIDENCE: 9 passed. `test_mutant_calendar_knowing_future_schedule_is_caught`: честный читатель проходит `_no_peek`, мутант (`known_from_of` → 2000-01-01) падает с «календарь видит расписание, объявленное после d». Также: мутант «предикат даты снят», «sha неверный», «перепутанный знак получили/потеряли» (`test_flags_known_answer_and_swapped_sign_mutant`), М17 известный ответ 0,5 + ln 2 − 1 и отказ при 16 бумагах. ЗАКРЫТ.

## G7 — прежние тесты t19 и новый зелёные; охрана sha ворот: новый модуль вне замыкания пакетов ворот
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_t19.py tests/test_gl3v_lgbm_t19_full.py tests/test_gl3v_lgbm_t19k.py tests/test_gl3v_lgbm_vorota_sha.py -q`
EXPECT: все passed
EVIDENCE: 53 passed, 5 failed — все 5 в `tests/test_gl3v_lgbm_vorota_sha.py` и красные не из-за моих файлов: таблица охраны `PKG` не знает ворот `H22-11.ENS.K` / `H22-18.ENSK1.K` (строки в VOROTA.csv есть; «нет пакета ворот в таблице охраны»); файл теста и VOROTA.csv не менялись (git diff пуст), красное было до листа. Мой модуль в замыкание не входит: `lgbm_h22m.closure.code_sha()` = 2a9e9114… = VOROTA.csv; sha `lgbm_h22g` (be6bee8d…) и `lgbm_h22k` (9e70721a…) = VOROTA.csv; `.files()` замыкания h22m не содержит t19. Не чинил (чужой файл, добавление строк — лист В13-H5A/дирижёр). ЗАКРЫТ С ОГОВОРКОЙ: красное охраны — внешнее, названо в отчёте.

## G8 — новых обучений нет; запись только во владение; `fwd / OTL / PROTOKOL_OTLOZH`, `.env` не открывались
CHECK: `git status --short | grep -v "^??.*UPR8"`; `grep -n "lightgbm\|fit_noes\|fit_step\|train_seed" models_v2/gl3v/lgbm_t19/pitk.py models_v2/gl3v/lgbm_t19/t19k.py models_v2/gl3v/lgbm_t19/t19k_md.py`
EXPECT: изменения только в владении; grep пуст
EVIDENCE: grep пуст; `git status`: мои — `T19.md` (M, дописан раздел), `GATES_T19K.md`, `T19K*.csv/.jsonl`, `pitk.py`, `t19k.py`, `t19k_md.py`, `tests/test_gl3v_lgbm_t19k.py`, `OTCHET_V13_T19K.md`; остальное в статусе (`gipotezy_h5_r4/`, `proverka/H5R2/`, `vorota/H5-7.SREZ/`, `lgbm_h5a/`, `tests/test_gl3v_lgbm_h5a.py`) — чужие листы. Новые файлы в `data/regen/gl3v_lgbm/t19/` не созданы (ряды не нужны: обучений нет). Запрещённые каталоги и `.env` не открывались. ЗАКРЫТ.

## ABANDON (только с причиной; гейт не удалять и не переписывать)
(нет)

## Реестр
закрыто 8 из 8 (G7 — с оговоркой: 5 красных в охране sha из-за отсутствия строк `.K` в её таблице, до листа); ABANDON: 0; pending: 0
