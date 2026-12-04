# GATES — лестница HAR-J снизу, h = 1, 04.12.2026

Карточка: `docs/plany/harj/LESTNICA_SNIZU.md` (8314e2ffc). Запуск: `export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=$PWD`; модуль `models_v2.gl3v.harj_h1.run`.

## G1 — пять пар (id, h = 1) зарегистрированы ДО счёта, ряды не старше регистрации
CHECK: python3 -m models_v2.gl3v.harj_h1.run --reg-check
EXPECT: зарегистрировано до счёта, результаты записаны: ok
EVIDENCE: «зарегистрировано до счёта, результаты записаны: ok», rc 0 (04.12 11:2x). Регистрация 11:18:45, первый счёт dev — после неё; записей реестра 6318 → 6328 (5 reg + 5 res), N программы 40199 → 40204.

## G2 — dev всех восьми ступеней посчитан, допуск записан, число допущенных
CHECK: python3 -c "import json;d=json.load(open('data/regen/gl3v/HARJ/H1/DEV.json'))['steps'];print(len(d),sum(v['admission']['admitted'] for v in d.values()))"
EXPECT: 8 8
EVIDENCE: «8 8»

## G3 — ряды 1в и 2 воспроизводят сохранённые (допуск 1e-9, dev и full)
CHECK: python3 -m pytest tests/test_gl3v_harj_h1_real.py -q -W ignore -k controls
EXPECT: passed
EVIDENCE: «4 passed, 5 deselected»; макс. отн. расхождение f: 1в dev 0, 1в full 2,2e-16, 2 dev 0, 2 full 0 (REZULTAT.md, «Контроли»)

## G4 — выбор записан в VYBOR.md раньше, чем посчитан full любой ступени выше выбранной
CHECK: python3 -m pytest tests/test_gl3v_harj_h1_real.py -q -W ignore -k order
EXPECT: passed
EVIDENCE: «1 passed, 8 deselected»; VYBOR.md 11:18:58, обход остановился на 1б (full считался только у 1а и 1б), остальные — командой --rest после записи

## G5 — таблицы пересчитываются из рядов и равны файлам; проверка ничего не пишет
CHECK: python3 -m models_v2.gl3v.harj_h1.run --out-check
EXPECT: таблицы пересчитываются из рядов и совпадают: ok
EVIDENCE: «таблицы пересчитываются из рядов и совпадают: ok», rc 0; тест `test_out_check_writes_nothing_and_is_green` — passed

## G6 — окна рядов: full — даты ≤ 2025-12-31, dev — даты и цели ≤ 2021-12-31
CHECK: python3 -m pytest tests/test_gl3v_harj_h1_real.py -q -W ignore -k window
EXPECT: passed
EVIDENCE: «1 passed, 8 deselected» (full: 39 492 строки у каждой своей ступени)

## G7 — тесты пакета, мутанты ловятся
CHECK: python3 -m pytest tests/test_gl3v_harj_h1_known.py tests/test_gl3v_harj_h1_pit.py tests/test_gl3v_harj_h1_walk.py tests/test_gl3v_harj_h1_real.py -q -W ignore
EXPECT: все passed
EVIDENCE: «60 passed in 4.88s»

## G8 — только свои файлы изменены (кроме реестра)
CHECK: git status --short | grep -v -E "harj_h1|docs/plany/harj/H1|data/regen/gl3v/HARJ|REESTR.csv|tests/test_gl3v_harj_h1" | grep -v "^??" | wc -l
EXPECT: 0
EVIDENCE: «0» (отслеживаемых изменений вне владения нет; изменён только `docs/otchety/gl3v/REESTR.csv` — через `common/reestr.py`)

## G9 — размер файлов пакета: файл ≤ 500 строк
CHECK: wc -l models_v2/gl3v/harj_h1/*.py | sort -n | tail -3
EXPECT: максимум < 500
EVIDENCE: максимум 164 (`run.py`), `report.py` 150

## Реестр
закрыто 9 из 9; ABANDON: 0; pending: 0
