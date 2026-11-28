# GATES — Р5-T1C9: HAR-J h = 22, цикл 9 (kodir, автор T1, 28.11.2026)

Закрыто 11 из 11. Ручных гейтов нет. Принятых ступеней нет (I1, I2 отвергнуты на dev), поэтому full HAR-J не считался — это результат гейта G8, а не пропуск.

## G1 — коэффициенты h1 FINAL: переоценка той же процедурой, шаг 1 рекурсии побитно равен сохранённому ряду FINAL h1
CHECK: pytest tests/test_gl3v_t1c9_known.py -k "final_h1"
EXPECT: ln ŷ шага 1 == `lnf` из `data/regen/gl3v/T1/T1-FULL-FINAL_h1.parquet` на общих ключах, без допуска
EVIDENCE: зелёные (синтетика и реальный ряд); реальный ряд — 39 492 строки (2017–2025), `max abs diff 0.0`, `bitwise equal True`; коэффициенты не сохранены (в `FIX_h1.json` только sha), переоценены движком `t1.engine`

## G2 — известный ответ: AR(1) → ρ^k·x (k = 1, 2, 5, 22), ручной расчёт двух шагов с компонентами w, m; мутанты (RV_{d+k}, Йенсен внутри рекурсии, длина 21/23) ловятся
CHECK: pytest tests/test_gl3v_t1c9_known.py
EXPECT: зелёные
EVIDENCE: 54 passed в наборе `tests/test_gl3v_t1c9_*.py` (97 passed вместе с `test_gl3v_t1c8_*`), известный ответ с atol 1e-12

## G3 — шаг рекурсии = сессия своей бумаги: tp = d + 22 сессии; календарные дни ловятся
CHECK: pytest tests/test_gl3v_t1c9_known.py -k sessions
EXPECT: зелёные
EVIDENCE: зелёные: `check_sessions` отказывает при tp = d + 22 календарных дня; `base_forecast` отказывается на таком tp

## G4 — PIT: модель h1 шага Y по парам года < Y − 1; PIT-среднее скачков по 252 строкам, кончающимся днём d; будущее не входит в рекурсию
CHECK: pytest tests/test_gl3v_t1c9_pit.py
EXPECT: зелёные, мутанты ловятся
EVIDENCE: зелёные: шаги ≤ 2018 не видят данных с 2019 (положительный контроль чувствителен), обучение с годом теста и с годом Y − 1 ловится (n_train), окно скачков d + 1 ловится критерием и на прогнозах

## G5 — контроли CL, CM, CU и правило принятия
CHECK: pytest tests/test_gl3v_t1c9_ctrl.py
EXPECT: зелёные
EVIDENCE: зелёные: вес ½, δ̄ по 252 датам ≤ d (< 60 → 0), CU сдвигает δ, не B0, 20 лагов из [252; n − 252], p = (1 + k)/21, каждое из условий (1)–(5) в одиночку отклоняет, абляция I2

## G6 — карточка до счёта; 8 пар dev регистрируются до расчёта; неизвестный флаг без записи; тесты не пишут в боевой реестр
CHECK: pytest tests/test_gl3v_t1c9_run.py tests/test_gl3v_t1c9_e2e.py; c9_run --reg
EXPECT: пары `T1-C9-*` в реестре раньше рядов `T1c9.*`; код и карточка в реестре = текущие
EVIDENCE: `--reg` 19:37:43 → «зарегистрировано новых пар: 8»; ряды `T1c9.*` созданы после (zapusk C9-dev 19:37:48); `test_real_series_files_are_not_older_than_their_registration` зелёный; код sha 67f994407d45, карточка sha 2763faa2cd1d

## G7 — dev: I1, I2, CL, CM, CU через zapusk; dev_*.csv, decision.json
CHECK: zapusk C9-dev: c9_run --dev
EXPECT: таблицы, decision.json, результаты 7 пар
EVIDENCE: `ZAPUSKI.csv` C9-dev ok rc 0; decision: выбран нет, принятых нет; 7 результатов дописаны в реестр

## G8 — full только принятым; без принятых — отказ до регистрации
CHECK: pytest tests/test_gl3v_t1c9_run.py -k full; c9_run --full
EXPECT: отказ без записи при отсутствии принятых
EVIDENCE: тесты зелёные; на сквозной синтетике (принудительное принятие) full-путь регистрируется перед счётом; в бою принятых нет, `--full` не запускался, пары `T1-C9-FI1/FI2` не регистрировались

## G9 — HAR-C h22 full: отдельная справочная строка (81); КЛ по (24)/(37) на собственном ряде; не в зачёт цели HAR-J
CHECK: pytest tests/test_gl3v_t1c9_harc.py; zapusk C9-harc: c9_run --harc
EXPECT: регистрация `T1-C9-HARC22-D` до dev, `T1-C9-HARC22-F` до full; раздел в C9_FULL.md
EVIDENCE: C9-harc ok rc 0; КЛ на dev выбрана KL0 (ни одна из шести не принята); М17 full 0.8816 (КЛ0); ряд dev побитно равен сохранённому ряду цикла 3B

## G10 — отчёты C9_DEV.md, C9_FULL.md генератором: `--write`, `--check` (по снимку, реестр не читает), неизвестный флаг — отказ
CHECK: c9_report --write; c9_report --check; c9_report --help; pytest tests/test_gl3v_t1c9_report.py
EXPECT: OK; rc 2 на неизвестном флаге; зелёные
EVIDENCE: `--write` → `--check` → OK; `--help` → rc 2 без записи; тесты зелёные (подмена числа в обоих отчётах ловится, реестр в `--check` не читается)

## G11 — владение и размеры
CHECK: wc -l models_v2/gl3v/t1c9/*.py tests/*t1c9*.py
EXPECT: ≤ 200; правки только в своих файлах
EVIDENCE: максимум 130 строк (`c9_run.py`); закрытые циклы, FIX, `_ctx.md` не менялись (общие файлы, в которые пишут инструменты: REESTR.csv, ZAPUSKI.csv — только дозапись)
