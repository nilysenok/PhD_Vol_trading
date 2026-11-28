# GATES — лист Р4-PRES (материалы презентации, Ж-314 п. 13, волна 4f)

Закрыто 11 из 11 (28.11.2026). Оговорка: `--check` зависит от `TAB_ITOG_3.5/3.6/3.7/3.8`, `FIG_ITOG_3.6`, `STAT/FINAL_ZH5.csv`; после переписывания `TAB_ITOG_3.5`/`3.7` листом Р4-TAB3c нужен `--write` (изменённый вход — красный «нужен --write», класс № 178).

## G1 Генератор пишет материалы по 10 слайдам
CHECK: `python3 -W ignore -m models_v2.gl3v.pres.build --write`
EXPECT: rc 0; файлы `SLAJD_3,4,5,6,7,13,14,16,24,25.md`, `PRES_INDEX.md`, `PRES_SNAPSHOT.json`
EVIDENCE: rc 0; «записано: PRES_INDEX.md, SLAJD_13.md, SLAJD_14.md, SLAJD_16.md, SLAJD_24.md, SLAJD_25.md, SLAJD_3.md, SLAJD_4.md, SLAJD_5.md, SLAJD_6.md, SLAJD_7.md»

## G2 `--check` совпадает с записанным
CHECK: `python3 -W ignore -m models_v2.gl3v.pres.build --check`
EXPECT: rc 0, «OK»
EVIDENCE: «OK», rc 0

## G3 Неизвестный флаг и вызов без флага — отказ без записи
CHECK: `pytest tests/test_gl3v_pres_cli.py`
EXPECT: passed (отказ rc 2, файлы PRES/ не изменились)
EVIDENCE: passed (в составе «76 passed in 2.33s» по `tests/test_gl3v_pres_*.py`)

## G4 Числа только из ячеек-источников; «число вписано в генератор» ловится
CHECK: `pytest tests/test_gl3v_pres_nonum.py`
EXPECT: passed (сканер чистый на `pres/*.py`; мутанты с вписанным числом пойманы; каждое десятичное число формулировки есть в ячейках слайда)
EVIDENCE: passed. Сканер в ходе работы поймал мою собственную вписанную цитату «29–64 %» в `s_res.py` — заменено цитатой из `ORIGINAL.md`.

## G5 Подменённое число в слайде ловится `--check`
CHECK: `pytest tests/test_gl3v_pres_check.py`
EXPECT: passed
EVIDENCE: passed (слайды 3, 7, 13, 16, 25; пропавший файл и снимок; изменившийся вход; `--check` ничего не пишет)

## G6 H1 не подаётся подтверждённой; гибрид h5/h22 — только «резерв», не достижение
CHECK: `pytest tests/test_gl3v_pres_claims.py`
EXPECT: passed (правила на реальных слайдах чисты; мутанты «резерв убран», «H1 подтверждена», «гибрид h22 достиг», «проект завершён», «H3 подтверждена» пойманы; сборка отказывает без слова «резерв» в источнике и при генераторе, теряющем резерв)
EVIDENCE: passed. Мутант «достиг цели» сначала не ловился (регулярное выражение не знало формы «достиг») — расширено, тест добавлен.

## G7 Первоначальные цитаты дословно есть в источниках
CHECK: `pytest tests/test_gl3v_pres_orig.py`
EXPECT: passed
EVIDENCE: passed (10 слайдов; битая цитата и слайд без цитат — отказ)

## G8 Слайд 24: состав = архивные 17 (п. 6 блока), расхождение показано, не исправлено молча
CHECK: `pytest tests/test_gl3v_pres_s24.py`
EXPECT: passed
EVIDENCE: passed (убрать GAZP, ROSN, GMKN; добавить IRAO, OGKB, LSRG; исходный список — в разделе «Первоначальное утверждение»)

## G9 Структура каждого слайда и статус из набора {подтверждается, изменено, снято}
CHECK: `pytest tests/test_gl3v_pres_struct.py`
EXPECT: passed
EVIDENCE: passed

## G10 Статический контроль
CHECK: `python3 -m py_compile models_v2/gl3v/pres/*.py`; `test_gl3v_pres_nonum.py::test_size_limits` (файл ≤ 200 строк, функция ≤ 40)
EXPECT: rc 0; passed
EVIDENCE: rc 0; passed

## G11 Соседние проверки не затронуты
CHECK: `python3 -W ignore -m models_v2.gl3v.stat.final --check`
EXPECT: rc 0
EVIDENCE: «OK: FINAL_* совпадают с пересчётом», rc 0 (вне `PRES/` ничего не записано)

# Раздел Р5-PRESFIX — подписи слайдов 7, 24, 25 и таблиц 2.1, 2.8 (28.11.2026)

## F1 Слайд 25: у QLIKE-итогов оговорка «общие ключи семи рядов (n)»
CHECK: `pytest -q tests/test_gl3v_pres_r5_labels.py`
EXPECT: passed (мутант «оговорка снята» падает)
EVIDENCE: 8 passed (pres_r5_labels); обе QLIKE-строки слайда 25 содержат «общих ключах семи рядов (n = 39236)»

## F2 Слайд 7, «Гибрид h1»: подпись не противоречит n
CHECK: `pytest -q tests/test_gl3v_pres_r5_labels.py`
EXPECT: passed; «итог» объяснён как посчитанный на общих ключах семи рядов (n = 39236), а не на ключах FIX_h1
EVIDENCE: passed; строка слайда 7: «D1 (цикл 2); ряд с ключами FIX_h1, но «итог» — на общих ключах семи рядов (n = 39236)»

## F3 Слайд 24 и таблица 2.1: название эмитента, не тип акции
CHECK: `pytest -q tests/test_gl3v_pres_r5_labels.py tests/test_gl3v_t2tab_r5_labels.py`
EXPECT: passed; в колонках названий нет « ао», «-ао», «ап»; источник назван в подписи
EVIDENCE: passed (14 passed вместе с F1, F2, F4); семь бумаг: Аэрофлот, РусГидро, Ростелеком, Мечел, ОГК-2, ФосАгро, ЛСР; источник — SOSTAV_17.md п. 4, сверка с tickers_list.csv без суффикса

## F4 Таблица 2.8: подпись центрального значения по факту (равенство медиане проверяется кодом)
CHECK: `pytest -q tests/test_gl3v_t2tab_r5_labels.py`
EXPECT: passed; подпись «медиана выборов шагов 2018–2021, одна для шагов 2022–2026»; мутант «значение ≠ медиане» получает другую подпись
EVIDENCE: passed; все 14 центральных значений LightGBM подтверждены пересчётом (0 «не совпало»). Центральное значение — НЕ медиана по всем годам: это hp шага 2022 = покомпонентная медиана (лог-шкала) выборов шагов 2018–2021 (`t3c5/fit.py:hp_ext`), копия на 2022–2026

## F5 Пересборка и проверки
CHECK: `pres.build --write`; `t2tab.build --write`; `cov.build --write`; три `--check`; `svod.build --check`; `pytest -q tests/test_gl3v_pres_*.py tests/test_gl3v_t2tab*.py tests/test_gl3v_cov_*.py`
EXPECT: rc 0
EVIDENCE: pres/t2tab/cov `--write` затем `--check` rc 0 у всех трёх; `svod.build --check` rc 0 («сверка ок»); pytest 218 passed
