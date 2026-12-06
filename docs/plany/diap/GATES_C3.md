# GATES — лист Ц3 (прогон, реестр, ворота, отчёт), kodir, 06.12.2026

Основание: `docs/plany/diap/C_KONTRAKT.md` (разделы 2.4 стыки 21–24, 2.5, 4, Т3.1–Т3.10), `zadaniya/C1_C2_C3_dvizhok.md`. Команды — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap`.

## G1 — все файлы владения есть, каждый ≤ 500 строк, функции ≤ 60 строк
CHECK: счётчик AST по `scripts/diap/c.py c_progon.py c_reestr.py c_vorota.py c_otchet.py` и `tests/diap/test_c_{progon,reestr,vorota,otchet,integr}.py`
EXPECT: все файлы существуют, максимум строк ≤ 500, самая длинная функция ≤ 60
EVIDENCE: c.py 90 строк (main 30); c_progon.py 208 (sverit_reestr 31); c_reestr.py 167 (dopisat 35); c_vorota.py 190 (sverit_vorota 33); c_otchet.py 204 (tablica 24); test_c_progon.py 312 (poschitat 19); test_c_reestr.py 194 (12); test_c_vorota.py 237 (16); test_c_otchet.py 198 (15); test_c_integr.py 169 (47). Закрыт.

## G2 — свои тесты Т3.1–Т3.9 проходят
CHECK: python3 -m pytest tests/diap/test_c_progon.py tests/diap/test_c_reestr.py tests/diap/test_c_vorota.py tests/diap/test_c_otchet.py -q
EXPECT: 0 failed
EVIDENCE: `76 passed in 1.14s` (код 0). Закрыт.

## G3 — каждая мутация «М:» Т3.1–Т3.9 ловится (копия файла во временном каталоге, тест падает)
CHECK: python3 <scratchpad>/mutacii_c3.py
EXPECT: таблица «тест — мутация — упал: да», нет строки «НЕТ»; база без мутаций зелёная
EVIDENCE: `БАЗА без мутаций: 76 passed in 1.08s`; `мутаций 36, упали 36, НЕ упали 0` (таблица — в C3_OTCHET.md). Закрыт.

## G4 — сквозной тест Т3.10 на настоящих Ц1 и Ц2 (синтетический рынок через `puti`)
CHECK: ls scripts/diap/c_{dannye,urovni,pokazateli,variant,signaly,ispolnenie,otbor,dvizhok}.py; python3 -m pytest tests/diap/test_c_integr.py -q; python3 -m pytest tests/diap -q -k "test_c_"
EXPECT: файлы соседей есть; интеграционный тест проходит; все `test_c_` зелёные
EVIDENCE: все восемь файлов на месте (появились во время работы); `3 passed in 8.08s`; `379 passed, 1088 deselected in 41.89s` (в этом числе тесты соседей). Закрыт. Оговорка: при общем прогоне тест `test_c_dvizhok.py::test_poryadok_vybor_dopusk_top_n` оставляет подмены в `sys.modules` (см. C3_OTCHET.md, «Ошибки соседей»); фикстура `mir` в `test_c_integr.py` берёт настоящие модули сама.

## G5 — режим «проверка» не вызывается нигде вне `c_vorota.otkryt` и только после записи замка
CHECK: grep -n proverka c.py c_progon.py c_reestr.py c_otchet.py; grep -n '"proverka"' c_vorota.py; pytest -k "zamok_do_chteniya"
EXPECT: в c.py — только строка-комментарий; в c_progon/c_reestr/c_otchet нет ничего; в c_vorota вызовы только внутри `with dannye.vorota(...)` после `_zapisat_zamok`; тест замка зелёный
EVIDENCE: grep: c.py:7 (docstring); c_progon, c_reestr, c_otchet — пусто; c_vorota.py:145 (`zagruzit("proverka")`) и :149 (`stavka("proverka", "dissertacii")`) — оба внутри `with dannye.vorota` (строка 144), `_zapisat_zamok` — строка 143. `test_otkrytie_uspeh_zamok_do_chteniya_i_povtor_otkaz` passed; мутация «замок пишется после чтения данных» ловится. Закрыт.

## G6 — таблица владельца: каждая строка ≤ 60 знаков (в том числе на крайних числах)
CHECK: python3 -m pytest tests/diap -q -k "shirina" (файлы test_c_otchet.py)
EXPECT: passed
EVIDENCE: `3 passed, 1464 deselected in 1.14s`; плюс на синтетическом мире сквозного теста: максимум длины строки ≤ 60 (`test_skvoznoj_...`). Закрыт.

## G7 — настоящий каталог `docs/plany/diap/cel/` не создан и не заполнен; настоящие данные не читались
CHECK: ls docs/plany/diap/cel; git status --short
EXPECT: «No such file or directory»; в статусе из Ц3 только файлы владения
EVIDENCE: `ls: docs/plany/diap/cel: No such file or directory`. В статусе (все `??`/`M`): мои — `scripts/diap/c.py c_progon.py c_reestr.py c_vorota.py c_otchet.py`, пять `tests/diap/test_c_{progon,reestr,vorota,otchet,integr}.py`, `docs/plany/diap/GATES_C3.md`, `C3_OTCHET.md`; чужие — файлы Ц1 и Ц2 (`c_dannye c_urovni c_pokazateli c_variant c_signaly c_ispolnenie c_otbor c_dvizhok` и их тесты), `GATES_C0.md`, `C_KONTRAKT.md`, `zadaniya/*`, `ZHURNAL.md` (изменён не мной). Закрыт.

## G8 — командная строка отвечает на `--help` и отказывает без аргумента
CHECK: python3 scripts/diap/c.py --help; python3 scripts/diap/c.py; echo $?
EXPECT: справка с четырьмя режимами; код возврата 2 без режима
EVIDENCE: справка с `--run, --vorota, --otchet, --check`; без аргумента: `c.py: error: one of the arguments --run --vorota --otchet --check is required`, `код=2`. Закрыт.

## G9 — байткод собирается
CHECK: python3 -m py_compile scripts/diap/c.py scripts/diap/c_progon.py scripts/diap/c_reestr.py scripts/diap/c_vorota.py scripts/diap/c_otchet.py
EXPECT: код возврата 0
EVIDENCE: `compile-ok`. Закрыт.

## Реестр
закрыто 9 из 9; ABANDON: 0; pending: 0
