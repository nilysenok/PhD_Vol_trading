# GATES — Ц6: пакет «для лучшего варианта» (`luchshij_c*.py`), kodir, 06.12.2026

Имена: вместо `c_luchshij*.py` — `scripts/diap/luchshij_c.py` (вход), `luchshij_c_tablicy.py`, `luchshij_c_ustoj.py`, `luchshij_c_tekst.py` (по уточнению дирижёра: не попадают под маску `c_*.py` в `sha_koda()`). `c.py` и остальные `c*.py` не менялись. Тесты: `tests/diap/test_c_luchshij.py` (22) и `test_c_luchshij_ustoj.py` (21).

## G1 — тесты листа
CHECK: python3 -m pytest tests/diap/test_c_luchshij.py tests/diap/test_c_luchshij_ustoj.py -q
EXPECT: 0 failed
EVIDENCE: 43 passed in 3.82s

## G1b — весь набор `-k test_c_`
CHECK: python3 -m pytest tests/diap -q -k test_c_
EXPECT: 0 failed
EVIDENCE: 586 passed, 1088 deselected in 54.85s

## G2 — `--luchshij` на настоящих открытиях собран; «среднее по 17» = `vorota.csv` и `reestr.csv`
CHECK: python3 scripts/diap/luchshij_c.py --luchshij
EXPECT: код 0; файл cel/luchshij.md; строки «сверка» все «ок»
EVIDENCE: код 0; сверка S5 V — макс. расхождение 4.2e-07, ок; S5 R 4.5e-07, ок; S6 V 4.3e-07, ок; S6 R 3.3e-07, ок; записано luchshij.md + 6 csv. Лучшая пара: S5 № 274 (открытие 1), S6 № 310 (открытие 5)

## G3 — `--luchshij --check`
CHECK: python3 scripts/diap/luchshij_c.py --luchshij --check
EXPECT: 0
EVIDENCE: «пакет: совпал с файлами», код 0 (сразу после записи; тест test_vypolnit_zapis_i_check_lovit_pravku_fajla: правка файла → код 1)

## G4 — мутации пойманы
CHECK: python3 -m pytest tests/diap/test_c_luchshij.py tests/diap/test_c_luchshij_ustoj.py -q -k mutac
EXPECT: все passed (проверка падает на подложенной ошибке)
EVIDENCE: 6 passed, 37 deselected: делитель 16 вместо 17; бутстрап без seed; `--ustoj` пишет в vorota.csv; `--ustoj` без проверки разрешения; лучшие сделки по возрастанию; Шарп года по всему окну. Плюс test_tablicy_ne_shire_60_i_61_znak_otkaz (строка 61 знак)

## G5 — `sha_koda()` не изменился
CHECK: python3 -c "import sys; sys.path.insert(0,'scripts/diap'); import c_dannye; print(c_dannye.sha_koda())"
EXPECT: 26af2cbedc44e5739daea2ded157bd1bd131a8e6bd179dac1e5068d0e3e0a6b8 до и после
EVIDENCE: до работы 26af2cbedc44e5739daea2ded157bd1bd131a8e6bd179dac1e5068d0e3e0a6b8; после — тот же

## G6 — ширина строк таблиц в md ≤ 60
CHECK: счётчик максимальной длины строк внутри ``` в cel/luchshij.md
EXPECT: максимум ≤ 60
EVIDENCE: 175 строк в таблицах, максимум 57 (пересчитано после последней сборки командой в тесте test_sobrat_md_…: ≤ 60)

## G7 — `--ustoj` на настоящих данных не запускался
CHECK: ls docs/plany/diap/cel/ustoj_prosmotry.csv docs/plany/diap/cel/propuska_ustoj.csv
EXPECT: «No such file» для обоих
EVIDENCE: No such file or directory для propuska_ustoj.csv и ustoj_prosmotry.csv

## G8 — `c.py --check` зелёный
CHECK: python3 scripts/diap/c.py --check; echo $?
EXPECT: 0
EVIDENCE: печать цела; пересчитано 195, только печать 116; ворота согласованы; код 0

## Реестр
закрыто 9 из 9; ABANDON: 0; pending: 0
