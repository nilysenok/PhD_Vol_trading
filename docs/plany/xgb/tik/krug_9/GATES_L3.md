# GATES — лист К9-Л3: отчёт и открытие кругов на новой опоре (st30_*), открытие круга 8; агент kodir, 07.12.2026

Основа: `zadaniya/KRUG_9.md` (лист К9-Л3), `zadaniya/KRUG_8.md` («Общее»), карточки `krug_8/KARTOCHKA_K8.md` и `krug_9/KARTOCHKA_K9.md` (п. 5), `.claude/rules/polnota.md`.
Файлы: `models_v2/gl3v/xgbtik/st30_*.py`, `tests/test_gl3v_xgbtik_st30_*.py`, `krug_8/{KANDIDATY.csv,CELI_K8.csv,VYBOR_K8.csv,STUPENI_K8.csv,OTCHET_KRUG_8.md}`, `krug_9/{GATES_L3.md,ZHURNAL_L3.md}`.
Запуск: `cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb && OMP_NUM_THREADS=1 python3 …`. Данные позже 27.02.2026 не читаются; открытие — один раз, после G1–G8 и зелёного `--suho`.

## G1 — правило выбора (чистая функция): известный ответ на синтетике (одна конструкция на h5 и h22; допуск по целям; «нет допущенных»; ничья 0,1 % в пользу k)
CHECK: pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st30_pravilo.py
EXPECT: passed
EVIDENCE: 8 passed in 0.24s

## G2 — мутанты правила пойманы: «статус по чтению Б», «дополнительная цель не проверяется», «выбор по full вместо dev», «h5 и h22 с разными опорами»
CHECK: pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st30_mutanty.py
EXPECT: passed
EVIDENCE: 5 passed in 0.19s (контроль без подмены + четыре мутанта)

## G3 — отказ ДО записи: неготовая ячейка, неопределённая форма, неконечный прогноз, нет цели, неизвестная ступень, цели ≠ TSELI, ряд K14 не тот, нет даты решения, широкая таблица — POPYTKI.csv и PROSMOTRY.csv не меняются; мутанты «запись попыток до проверки» и «пробная сборка отключена» пойманы
CHECK: pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st30_otkaz.py
EXPECT: passed
EVIDENCE: 10 passed in 2.69s

## G4 — метрики в двух чтениях: известный ответ (А ≠ Б только строками конца декабря; ряд K14 даёт 0,482459 / 0,729579 / 0,901400 в А), заполнение целей конца декабря, отказы чтения
CHECK: pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st30_metrika.py
EXPECT: passed
EVIDENCE: 8 passed in 0.73s

## G5 — запись попыток: нарастающий номер, повтор пары — просмотр, `--peresobrat` без новых попыток, `--check` без записи; отчёт: таблицы не шире 60 знаков, цель / факт / откл / статус на новой и старой опоре; мутант «статус отчёта по чтению Б» пойман
CHECK: pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st30_otchet.py
EXPECT: passed
EVIDENCE: 10 passed in 7.51s

## G6 — точка расширения: пакет ступеней по реестру (формы, готовность, горизонты); синтетический пакет круга 9 с формой G0 проходит `--suho` и `--otkryt`; `st29_stages.API30` подключается
CHECK: pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st30_reestr.py
EXPECT: passed
EVIDENCE: 4 passed in 1.64s

## G7 — файл кандидатов круга 8 по карточке (п. 3 и 5): выбор T12_25k12, T12_25kp12 (h1), T12_25kv100, T12_25kpv100 (h5, h22); рядом и справка; без T25ku25 на h22
CHECK: python3 -m models_v2.gl3v.xgbtik.st30_run --kandidaty-k8-check
EXPECT: «KANDIDATY.csv совпал»; строк 16
EVIDENCE: «KANDIDATY.csv совпал; строк 16»

## G8 — `--suho --krug 8` на боевых ячейках: готовность всех ячеек и форм, dev, K14 = 0,4825 / 0,7296 / 0,9014 (A); только dev
CHECK: python3 -m models_v2.gl3v.xgbtik.st30_run --suho --krug 8
EXPECT: «сухая проверка: ошибок нет»
EVIDENCE: «K14 h1: полное окно (А) 0.4825; K14 h5: … 0.7296; K14 h22: … 0.9014 / сухая проверка: ошибок нет; ступеней 8, пар (ступень, форма) 88»; dev совпал с `krug_8/OCENKA_dev_L3.csv` (T12_25k12 h1 0,3017; T25ku25 h5 0,3828; T12_25kv100 h22 0,6290)

## G9 — пакет тестов: все `tests/test_gl3v_xgbtik_*.py`; красные только прежние (5: sravn_k7_version ×3, tabl_k7_real, tabl_real)
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings $(ls tests/test_gl3v_xgbtik_*.py) > krug_9/pytest_L3.txt
EXPECT: красные — только перечисленные пять
EVIDENCE: НЕ ЗАКРЫТ: до открытия (после переименования st30_otchet → st30_report) красных 5, как ожидалось; после открытия круга 8 — 8 красных, 1396 зелёных (10 мин 48 с). Три новых — стражи реестра ступеней (`sravn_reestr`, `st14_reestr`, `st22_reestr`): ступени T25* и T12_25* боевого POPYTKI.csv не зарегистрированы прежними обёртками (`st22_stages.NEW_PACKAGES`, `sravn_data.register_all` — вне владения листа). Решение дирижёра — в ZHURNAL_L3.md.

## G10 — открытие круга 8 (один раз): sha256 POPYTKI.csv и PROSMOTRY.csv до; после — число добавленных строк; номера подряд
CHECK: sha256sum POPYTKI.csv PROSMOTRY.csv; st30_run --otkryt --krug 8 --da "…"; wc -l; tail POPYTKI.csv
EXPECT: добавлено 88 попыток (8 ступеней × 11 форм), номера 771–858, просмотров 0
EVIDENCE: до `7a49348a07c5bdf8…ad9c3` (771 строка) / `b5dd8cca0ba09710…da7328` (6840); «попыток добавлено 88 (№ 771–858), повторных просмотров 0»; после `abeb36b2cf9b6521…6db0ef` (859 строк) / PROSMOTRY без изменений. Затем `--peresobrat --krug 8` (правка таблицы «рядом»): попыток 0, просмотров +88 (6928 строк, `400a759d…ab80b`).

## G11 — после открытия: `--check --krug 8` — файлы круга совпали побайтно; таблицы не шире 60 знаков (в знаках, не в байтах)
CHECK: python3 -m models_v2.gl3v.xgbtik.st30_run --check --krug 8; python3 -c (счёт строк таблицы OTCHET_KRUG_8.md длиннее 60 знаков)
EXPECT: «сверка: 3 файла совпали»; 0
EVIDENCE: «сверка: 3 файла совпали»; длинных строк таблиц 0, максимум 51 знак

## G12 — ожидаемый интерфейс `st29_*` описан в журнале листа, точка расширения проверена тестом (G6)
CHECK: grep -c "API30" krug_9/ZHURNAL_L3.md
EXPECT: ≥ 1
EVIDENCE: 3 (строки раздела «API30» журнала) + тест `test_load_all_connects_st29_api30` (G6)

## Реестр
закрыто 11 из 12; ABANDON: 0; pending: 0; не закрыт: G9 (3 красных — следствие открытия круга 8, чинить вне владения листа).
