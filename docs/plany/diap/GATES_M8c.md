# GATES — M8c, устойчивость: вклад отдельных сделок, честные сводки, тесты, kodir, 05.12.2026

Задание — `zadaniya/M8c_ustojch_pravki.md`. EVIDENCE — вывод команд 05.12.2026 08:4x–08:5x по `date`. Пара на момент последнего запуска: S5 №209 × S6 №307 (лучшая по мере), S5 №318 × S6 №315 (выбраны по 2018–2021); `m_pary.csv` изменён 06:21:56, `m_vybor_po_validacii.csv` — 06:22:19 (не менялись во время работы).

## G1 — команда пишет восемь таблиц; `--check` — OK; `--otchet` пишет M7_OTCHET.md
CHECK: python3 scripts/diap/m_ustojch.py; python3 scripts/diap/m_ustojch.py --otchet; python3 scripts/diap/m_ustojch.py --check
EXPECT: код 0; «записано 8 таблиц»; `--otchet` пишет файл; `--check` печатает `OK`
EVIDENCE: «разность с реестром 0.000e+00; записано 8 таблиц; 9 с» (код 0); «записан M7_OTCHET.md» (код 0); `--check`: «разность с реестром 0.000e+00», «OK», код 0 (сверяет теперь и отчёт). `--sverka-reestr`: «0.000e+00 ≤ 1e-06».

## G2 — контроль S6 № 307: крупнейшая сделка, доля, Шарп без неё
CHECK: чтение tables/m_ustojch_sdelki.csv (строка nomer 307)
EXPECT: OGKB 01–05.08.2025, длинная, доля около 93 %, Шарп без неё около −0,004
EVIDENCE: «OGKB, 2025-08-01 — 2025-08-05, длинная, +5,30 %»; доля 0,931714 (93 %); `sharpe_bez_krupnejshej_sdelki` −0,004071; без двух крупнейших −0,038193; входов 8, торговало 5 бумаг, доход всего 0,334646 % (аналитик: 0,335) — расхождений нет. Сдвиг № 307 по изменившим: изменили 19, не изменили 10, доля Шарпа выше нуля 0,789474 (79 %), медиана 0,054817 (0,055) — совпало. Прочие: № 209 — TATN 21.02.2022, 77 %, Шарп без неё 0,023; № 318 — доход всего −0,064 %, доля не определена (пометка); № 315 — MTLR 05–06.09.2022, 316 % (прочие сделки убыточны), Шарп без неё −0,096.

## G3 — прежние столбцы bez_bumagi и sdvig побайтно прежние (варианты, оставшиеся в парах)
CHECK: скрипт сверки копии таблиц до правки (scratchpad/old) с новыми по прежним столбцам (g3.py): 7 таблиц, 4 варианта
EXPECT: расхождений 0
EVIDENCE: bez_bumagi 72 строки, sdvig 124, butstrap 8, gody 16, ispolnenie 8, period2 8, hvost 4 — «итого расхождений 0», код 0. Заголовки прежних столбцов — те же и на тех же местах; новые — справа. Оговорка: прежние столбцы СВОДКИ сдвигов оставлены (считают и неизменившие сдвиги); честная сводка — новые `izm_*` (см. отчёт).

## G4 — тесты и мутации
CHECK: python3 -m pytest tests/diap -q -k test_m_ustojch; python3 -m pytest tests/diap -k "test_m_ustojch and myutaciya" -v
EXPECT: passed, 0 failed; мутации ловятся
EVIDENCE: «83 passed, 665 deselected» (было 44); мутаций 21, все passed. Новые (исходный код мутируется заменой фрагмента, `test_m_ustojch_myutacii.mutant`, тест проходит на оригинале и падает на мутанте): разворот не делит сделку; крупнейшая по модулю; обнуление сделки не обнуляет; «без бумаги» — все бумаги торговавшие / торговавшая по чужой бумаге; `>=` вместо `>` в «без бумаги» и в сводке сдвигов; сводка сдвигов считает неизменившие; бутстрап — сдвиг индексов одной из доходностей на 1 (в `butstrap` и в `sharpe_po_indeksam`); зерно 20261206, повторов 1000, блок 5; пять зёрен → одно; делитель хвоста — торговавшие бумаги; граница карты 01.01.2026 → 03.02.2026. Весь `tests/diap`: 787 passed, 4 failed — чужие файлы (`test_m_itog.py` ×2, `test_m_krug4_povtor.py`, `test_m_mutacii_integr.py`), с моими правками не связаны (модули соседних кодеров в работе).

## G5 — даты
CHECK: python3 scripts/diap/m_ustojch.py --daty; grep дат 2026-02-04 и позже в выходах
EXPECT: после 03.02.2026 дат нет; в таблицах периода печати — не позже 30.12.2025
EVIDENCE: m_period2 и m_hvost — 2026-02-03; ispolnenie — 2025-12-30; sdelki — 2025-08-05; gody, bez_bumagi, sdvig, butstrap — дат нет. grep по M7_OTCHET.md и таблицам: только 2026-01-05 (начало хвоста, 4) и 2026-02-03 (8).

## G6 — из моих изменений только файлы владения
CHECK: git status --short -uall (мои файлы)
EXPECT: m_ustojch*.py, test_m_ustojch*.py, m_ustojch_*.csv, M7_OTCHET.md, GATES_M8c.md; m_period2.csv, m_hvost.csv — без изменений
EVIDENCE: изменены: scripts/diap/m_ustojch.py, m_ustojch_sdvig.py, m_ustojch_stat.py; новые: m_ustojch_sdelki.py, m_ustojch_otchet.py, tests/diap/test_m_ustojch_myutacii.py, test_m_ustojch_sdelki.py, test_m_ustojch_tablicy_m8c.py; таблицы m_ustojch_bez_bumagi, m_ustojch_butstrap, m_ustojch_sdvig (изменены), m_ustojch_sdelki (новая); M7_OTCHET.md (пересобран), GATES_M8c.md. m_period2.csv и m_hvost.csv побайтно прежние. Остальное в `git status` — соседних кодеров.

## Реестр
закрыто 6 из 6; ABANDON: 0; pending: 0. Оговорка: после круга 4 пара может смениться — перезапуск `python3 scripts/diap/m_ustojch.py`, затем `--otchet`, `--check`.
