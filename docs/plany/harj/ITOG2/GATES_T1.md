# GATES — Т1, тесты файлов потерь HAR-J (блок 8, круг 1), kodir в роли тестировщика, 06.12.2026

Схема файлов — `docs/zadaniya/2026-12-06_harj_blok8_krug1_pravki.md`, раздел К3, п. 2. Код пакета (`models_v2/`) не правится. Исходное состояние `git status --short models_v2` на 16:38 — пусто.

## G1 — тесты п. 1 прошли на файлах К3 (или «не прогнаны: файлов нет»)
CHECK: `python3 -m pytest -q tests/test_gl3v_harj_itog2_poteri.py`
EXPECT: все тесты на файлах потерь прошли (12 файлов); иначе — «не прогнаны: файлов нет» / разбор отступления автора от схемы
EVIDENCE: 16:46:52, после пересборки автором (файлы 16:46:25, README 16:46:26): `40 passed in 1.02s` (код 0). Первый прогон 16:40 на файлах автора до обновления README: 39 passed, 1 failed (`test_sha256_equal_readme` — в README ещё не было строк POTERI); после обновления README — прошёл.

## G2 — каждый из пяти мутантов роняет свою проверку
CHECK: `python3 -m pytest -q tests/test_gl3v_harj_itog2_poteri.py -k mutant`
EXPECT: 5 тестов-мутантов прошли (проверочная функция отказала на каждом мутанте; контрольный эталон без мутации проходит все проверки)
EVIDENCE: `5 passed, 35 deselected in 0.44s`; положительный контроль `test_oracle_passes_all_checks` (6 параметров) — в составе 40 passed. Мутанты проверяют текст отказа (`match=`): loss с переставленными f и rv и loss без «−1» — «loss расходится»; v_m17 по году цели (h1, h5, h22) — «v_m17 расходится»; пропущенная строка — «строк»; циклический сдвиг loss внутри бумаги — «loss расходится».

## G3 — состав каталога: ожидание 25 файлов
CHECK: `python3 -m pytest -q tests/test_gl3v_harj_itog2_ryady.py`
EXPECT: прошёл с ожиданием 25 (точный список имён); до появления файлов К3 падает только `test_ryady_file_set_is_exact`
EVIDENCE: `6 passed in 0.76s` (в каталоге `ls docs/plany/harj/ITOG2/ryady | wc -l` → 25); до появления файлов К3 падал только `test_ryady_file_set_is_exact` (13 ≠ 25). Весь набор `tests/test_gl3v_harj_itog2_*.py`: `94 passed in 47.68s`.

## G4 — код пакета не тронут моими правками
CHECK: `git status --short models_v2` (сверка с исходным пустым состоянием; правки автора К3 в `models_v2/gl3v/harj_itog2/` — не мои, называются отдельно)
EXPECT: в `models_v2/` нет моих изменений
EVIDENCE: мои записи — только `tests/test_gl3v_harj_itog2_poteri.py`, `tests/test_gl3v_harj_itog2_ryady.py` (состав каталога), этот файл. В `models_v2/` изменены/добавлены файлы автора К3 (`harj_itog2/i2_filtr.py`, `i2_ryady.py`, `i2_tekst2.py`, `i2_vyhody.py`, `i2_chtenie.py`, `i2_poteri.py`, `i2_poteri_tekst.py`, `i2_tekst4.py`) и `harj_centr/` (К2) — появились после 16:38, не мной.

## ABANDON
(нет)

## Реестр
закрыто 4 из 4; ABANDON: 0; pending: 0
