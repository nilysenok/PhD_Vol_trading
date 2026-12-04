# GATES — лист В10-H22M5 (LightGBM h22: структурно другие члены ансамбля, только dev), kodir, 04.12.2026

Все команды — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; `R = /Users/nilysenok/Developer/PhD_Vol_trading_gl3v` (`--data-root`). Файл записан до кода и до первого обучения (23:20 по `date`), все EVIDENCE были `pending`; заполнены выводом прогонов 04.12.2026 23:33–00:00 (по `date`). Формулировки гейтов и EXPECT не менялись.

## G1 — версия LightGBM и параметры названы по установленной версии
CHECK: `python3 -c "import lightgbm; print(lightgbm.__version__)"`
EXPECT: `4.6.0`; параметры карточек (`linear_tree`, `linear_lambda`, `extra_trees`, `colsample_bytree` ≡ `feature_fraction`, `n_jobs`) есть в установленной библиотеке; проба `bagging_by_query` на синтетике описана в H22-30 до счёта
EVIDENCE: `4.6.0`; в `lib_lightgbm.dylib` найдены строки linear_tree, linear_lambda, extra_trees, feature_fraction, bagging_by_query; проба bagging_by_query (ошибка на обучении 1,155 против 0,462 при 100 деревьях, доля 0,6) записана в H22-30; rc 0

## G2 — три карточки записаны со всеми полями и зарегистрированы (sha256, время) до первого обучения нового члена
CHECK: `python3 -W ignore -m models_v2.gl3v.lgbm_h22n --check-cards`
EXPECT: `cards: OK` (sha карточек = REGISTR.md; время регистрации раньше времени записи первого ряда нового члена в `data/regen/gl3v_lgbm/h22n/`)
EVIDENCE: `cards: OK`, rc 0. Регистрация 23:20:58; дополнение H22-29_ADD1 23:32:14; первые ряды: F3k 23:33:14, H29 23:39:06, H30 23:44:19, H31 23:48:09

## G3 — известный ответ: свой проход схемы F3 воспроизводит сохранённый dev-ряд F3 (и три зерна NOES) побитно
CHECK: `python3 -W ignore -m models_v2.gl3v.lgbm_h22n --data-root R --known` (возобновляемая; повторять до `known: DONE`)
EXPECT: `max |Δ ln F| = 0.0` для F3 и `0.0` для каждого из зёрен NOES; не сошлось — стоп
EVIDENCE: `known: NOES seed 42/43/44: max |Δ ln F| = 0.0 … побитно: True`; `known: F3 max |Δ ln F| = 0.0 … побитно: True`; `known: DONE`; data_sha входов совпал (f40fe3fbcfe69fc6); rc 0

## G4 — вложение: третий член с весом 0 даёт ENS побитно (М17 dev 0,434459)
CHECK: `python3 -W ignore -m models_v2.gl3v.lgbm_h22n --data-root R --nest`
EXPECT: `nest: max |Δ| = 0.0`, `M17 ENS 0.434459`, ряд MON.ALL равен сохранённому `data/regen/gl3v_lgbm/h22c/MON_ALL.h22.dev.parquet`
EVIDENCE: `nest: max |Δ| w0→ENS = 0.0, ENS против сохранённого = 0.0, M17 ENS 0.434459`; rc 0

## G5 — тесты листа зелёные, включая PIT-границы обучения, прореживание, bagging по датам, вложение, `--check` не пишет
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_h22n*.py tests/test_gl3v_lgbm_vorota_sha.py -q`
EXPECT: `passed`, 0 failed
EVIDENCE: `39 passed in 29.15s`, rc 0 (members 12, ens 8, guard 8, mutants 6, vorota_sha 5). Хук после правки несколько раз сообщал о падении промежуточных состояний (первая версия тестов шла дольше 60 с; состояние до исправления n_jobs); итоговое состояние зелёное

## G6 — мутанты ловятся (год Y−1 в обучении; прореживание с утечкой; bagging по строкам вместо дат; вес третьего члена ≠ 0 при «нуле»; ключ ряда без хэша кода)
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_h22n_mutants.py -q`
EXPECT: каждый мутант вызывает отказ теста-ловушки; `passed`
EVIDENCE: `6 passed`; напечатано MUTANT-CAUGHT: год Y−1 в обучении; прореживание с утечкой; bagging по строкам; вес 0 ≠ 0; ключ без хэша кода. Дополнительно в других файлах: фильтр после загрузки, правка карточки после регистрации

## G7 — обучены три члена: 15 + 15 + 75 малых моделей, все ряды dev на месте
CHECK: `python3 -W ignore -m models_v2.gl3v.lgbm_h22n --data-root R --status`
EXPECT: `H29 15/15`, `H30 15/15`, `H31 75/75`; max t⁺ рядов ≤ 2021-12-30; ключи (код, входы) совпали
EVIDENCE: H29 models_done 15/15, H30 15/15, H31 75/75, F3k 15/15, stale_files 0; max t⁺ кадра dev 2021-12-30 (`H22N_META.csv`: max_tp_fit шагов ≤ 31.12.(Y−2)); ключи совпали (load_member не отказал)

## G8 — таблица и вердикты по каждому условию каждой карточки, контроль «копия MON»
CHECK: `python3 -W ignore -m models_v2.gl3v.lgbm_h22n --data-root R --table` затем `--check` (ничего не пишет)
EXPECT: `check: OK`; в `H22N_DEV.csv` три члена × условия (а)–(ж), контроль, итог
EVIDENCE: `--table` записал 12 файлов; `--check`: `check: OK`, rc 0; контрольная сумма mtime файлов результатов до и после `--check` одинакова; в `H22N_VERDICT.csv` 7 условий × 4 строки

## G9 — только t⁺ ≤ 31.12.2021: отказ в коде; запрещённые каталоги и full не читались
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_h22n_guard.py -q` и просмотр `H22N_READ.csv`
EXPECT: `passed`; во входах нет `full`, `fwd`, `OTL`, `ZHURNAL`, `vorota`, `itog`, `srav`, `t19`, `H22KF`, дивидендных файлов и K1
EVIDENCE: guard 8 passed; `H22N_READ.csv` — 11 файлов (календарь, ряды T3c3/T3c11/T3c7, features_all), запрещённых имён нет (тест `test_recorded_inputs_have_no_banned_names` passed)

## G10 — файлы кода ≤ 500 строк; пакеты слоёв, ворот, t3c3, t3c11 не изменены
CHECK: `wc -l models_v2/gl3v/lgbm_h22n/*.py | sort -n | tail -3; git status --short models_v2/gl3v | grep -v lgbm_h22n`
EXPECT: максимум ≤ 500; вторая команда пуста
EVIDENCE: максимум 116 строк (outputs.py). Вторая команда не пуста из-за чужих листов (lgbm_t19, lgbm_h1g, lgbm_h22m — не мои); та же проверка по защищённым пакетам (lgbm_h22a, h22c, h22f, h22g, h22k, h1a, h1b, h1f, t3, t3c3, t3c11, test_gl3v_lgbm_vorota_sha.py): 0 изменённых файлов

## G11 — полный отчёт с таблицей по трём членам
CHECK: `python3 -W ignore -m models_v2.gl3v.lgbm_h22n --data-root R --check` и наличие `docs/plany/lgbm/rezultat/H22N/OTCHET_V10_H22M5.md`
EXPECT: `check: OK`; файл есть; числа отчёта = `H22N_DEV.csv`
EVIDENCE: `check: OK`; файл есть; числа таблицы отчёта переписаны из `H22N_DEV.csv` (эффекты −40,77 / −9,82 / −3,12 %, контроль +2,72 %)

## ABANDON (только с причиной; гейт не удалять и не переписывать)
—

## Реестр
закрыто 11 из 11; ABANDON: 0; pending: 0
