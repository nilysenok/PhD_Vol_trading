# GATES Ц21б — объём блока M30 через границу дня

G1. Тест на трёх днях с дырами на стыках
- CHECK: `python3 -m pytest tests/diap/test_c_c14_blok_dni.py -q`
- EXPECT: 3 passed
- EVIDENCE: `3 passed in 0.54s`

G2. Мутация аналитика (ключ блока без дня, `c_blok.py:21`) ловится
- CHECK: тест `test_mutaciya_kluch_bez_dnya_lovitsya` (подмена текста модуля в памяти, `pytest.raises(AssertionError)`)
- EXPECT: passed
- EVIDENCE: passed (входит в G1)

G3. Общий набор без падений от нового файла
- CHECK: `python3 -m pytest tests/diap -q -k test_c_`
- EXPECT: 0 failed
- EVIDENCE: 3 failed, 1538 passed — все 3 в `test_c_c14_paket.py::test_tekst_i_sosedi_sobirayutsya_do_60_znakov[...]`; файл не мой, параллельно идёт правка `luchshij_c_portfel.py` листом Ц21а (в `git status` изменён). Мой файл: 3 passed. НЕ закрыт до слияния Ц21а — перезапустить после.

## Причина п. 2 (C_DIAP_SKRIPTY в общем прогоне)
40 файлов `tests/diap` делают `sys.path.insert(0, <репозиторий>/scripts/diap)` безусловно, затем `import модуль`. Модуль кэшируется в `sys.modules` при первом импорте; кто импортировал первым, тот и задал версию. Файл, который уважает `C_DIAP_SKRIPTY`, получает уже загруженный репозиторный модуль, если до него в прогоне прошёл файл с безусловным путём (или наоборот путь копии вставлен позже и стоит не первым).
Предложение (отдельным заданием): общий `tests/diap/conftest.py`, который в начале сессии ставит в `sys.path[0]` каталог `C_DIAP_SKRIPTY` (иначе репозиторный) и больше никто его не меняет; из 40 файлов убрать собственные `sys.path.insert` (список: `grep -l "sys.path.insert" tests/diap/*.py`, например `test_c_c10_stress.py:15`, `test_c_otchet.py:13`, `test_c_c13_polya.py`); добавить тест conftest: при заданной переменной `c_blok.__file__` лежит в её каталоге.
Здесь: новый тест читает текст `c_blok.py` из `C_DIAP_SKRIPTY`/репозитория и исполняет в памяти — от порядка не зависит.
