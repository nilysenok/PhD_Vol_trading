# GATES — M7, второй период, хвост и устойчивость лучших вариантов, kodir, 05.12.2026

Задание — `zadaniya/M7_ustojchivost.md`. EVIDENCE — вывод команд, выполненных 05.12.2026 в 05:1x по `date` (после записи файла гейтов).

## G1 — команда пишет семь таблиц для четырёх вариантов (S5 и S6 × две роли); `--check` — OK
CHECK: python3 scripts/diap/m_ustojch.py; python3 scripts/diap/m_ustojch.py --check
EXPECT: код 0; семь файлов в tables/; `--check` печатает `OK`
EVIDENCE: первая команда: «записано 7 таблиц», код 0, 8 с; вторая: «OK», код 0. Таблицы: m_period2 (8 строк), m_hvost (4), m_ustojch_gody (16), m_ustojch_bez_bumagi (72 = 4 × (17 + сводка)), m_ustojch_sdvig (120 = 4 × (база + 28 сдвигов + сводка)), m_ustojch_butstrap (8), m_ustojch_ispolnenie (8).

## G2 — показатели периода печати (m_period2.csv) и исходные показатели (m_ustojch_ispolnenie.csv) совпадают с реестром, разность ≤ 1e-6
CHECK: python3 scripts/diap/m_ustojch.py --sverka-reestr
EXPECT: макс. разность ≤ 1e-6, код 0
EVIDENCE: «максимальная разность с реестром 0.000e+00 ≤ 1e-06», код 0. Дополнительно независимо: `l7_ocenka.ocenit` по позициям частей на период 2 (до 03.02.2026) против строк «период 2» m_period2.csv — разности ≤ 5e-7 (округление до 6 знаков) у всех четырёх вариантов.

## G3 — позиции хвоста строятся по данным до 01.01.2026: подмена цен 2026 года не меняет выбранные конфигурации хвоста
CHECK: python3 -m pytest tests/diap -q -k "test_m_ustojch_hvost"
EXPECT: passed
EVIDENCE: «10 passed, 600 deselected» (подмена цен с 01.01.2026 не меняет выбор для 7 вариантов отбора на дате 01.01.2026; мутация «окно включает бар с ценой 2026 года» поймана; карта частей ≤ 01.01.2026 — на реальных частях проверяется при каждом запуске, `proverit_hvost_karty`).

## G4 — тесты по известному ответу на каждую таблицу; четыре мутации ловятся
CHECK: python3 -m pytest tests/diap -q -k test_m_ustojch
EXPECT: passed, 0 failed (мутации: делитель 17 вместо 16; сдвиг исполнения назад; бутстрап разными индексами; сдвиг параметра на ту же конфигурацию)
EVIDENCE: «44 passed, 566 deselected»; `-k "test_m_ustojch and myutaciya" -v`: 5 passed (четыре мутации задания + мутация окна для G3), каждая — `pytest.raises(AssertionError)` на известном ответе после подмены функции.

## G5 — дат после 03.02.2026 в выходах нет; в таблицах 3–7 дат после 30.12.2025 нет
CHECK: python3 scripts/diap/m_ustojch.py --daty
EXPECT: код 0; печатает максимальную дату по каждой таблице
EVIDENCE: m_period2 и m_hvost — 2026-02-03; m_ustojch_ispolnenie — 2025-12-30; gody, bez_bumagi, sdvig, butstrap — дат нет; код 0. Тест `test_m_ustojch_hvost_proverit_daty` — отказ при дате позже границы.

## G6 — в рабочей копии из моих изменений только файлы владения
CHECK: git status --short -uall | grep -i "ustojch\|period2\|hvost\|M7"
EXPECT: m_ustojch*.py, test_m_ustojch*.py, m_period2.csv, m_hvost.csv, m_ustojch_*.csv, M7_OTCHET.md, GATES_M7.md
EVIDENCE: 4 модуля scripts/diap/m_ustojch*.py, 4 файла tests/diap/test_m_ustojch_*.py, 7 таблиц, M7_OTCHET.md, GATES_M7.md — все `??`; других моих изменений нет (остальное в `git status` — соседних кодеров).

## Реестр
закрыто 6 из 6; ABANDON: 0; pending: 0. Оговорка: пара вариантов может смениться после круга 3 — тогда перезапуск `python3 scripts/diap/m_ustojch.py` и `--check`.
