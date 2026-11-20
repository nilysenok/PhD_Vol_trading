# GATES — тестировщик инструмента заморозки `models_v2/s19/dre2_freeze.py` (FRZT, 20.11.2026)

Файлы: `tests/dre2_freeze_helpers.py`, `tests/test_dre2_freeze.py`, `tests/test_dre2_freeze_trace.py`, `tests/test_dre2_freeze_mut.py`. Мутанты — копии в scratchpad `frzt/`. Код инструмента не правился; `FREEZE_r3.json` не создан (тесты сверяют снимок, № 204 г).

## G1 быстрые тесты: замыкание, состав, самопроверка, запись, читатель
CHECK: python3 -W ignore -m pytest tests/test_dre2_freeze.py tests/test_dre2_freeze_trace.py tests/test_dre2_freeze_mut.py -q -p no:cacheprovider
EXPECT: 0 failed; ≤ 60 с
EVIDENCE: 70 passed, 1 skipped (медленный), 1 xfailed, 11,7 с

## G2 мутанты пойманы (38)
CHECK: python3 -W ignore -m pytest tests/test_dre2_freeze_mut.py -q -p no:cacheprovider
EXPECT: каждый `test_mutant_is_caught[...]` проходит (боевой модуль проходит, копия падает)
EVIDENCE: 38 мутантов пойманы: импорт только верхнего уровня; литерал пути; `import_module`; относительный импорт; `from p import sub`; без `__init__`; без статического замыкания; записанное не исключено; EXCL (3 префикса) не исключён; артефакты карты не добавлены; .py в артефактах; 5 ветвей самопроверки; `document` (sha_code, v, packages, sha артефактов и файлов, без python, без torch); диапазон энкодеров; перезапись; не атомарно; хвост tmp; тихая гонка; неверный sha; отказ `--write` после трассы; трасса (append, O_RDWR, sys.modules); `run_trace` (rc, отказ дочернего). Эквивалентный: снятие одной `p.exists()` (вторая линия — `os.link`), тест `test_exists_check_alone_is_equivalent...`

## G3 читатель принимает честный файл и отказывает при подмене
CHECK: python3 -W ignore -m pytest tests/test_dre2_freeze.py -q -k "load_freeze or honest" -p no:cacheprovider
EXPECT: честный — принят, (sha_code, sha файла) верны; подмена sha файла / артефакта, удаление otkrytie / модуля s19 / `dre2_freeze.py`, чужие numpy и python, нет packages, файл/артефакт отсутствует, чужой sha_code, нет файла заморозки, правка байтов / удаление / новый модуль s19 после заморозки — отказ
EVIDENCE: все проходят (10 подмен документа с согласованным sha_code + sha_code + 4 подмены на диске)

## G4 выход трассы: запись не входит, scratchpad не входит
CHECK: python3 -W ignore -m pytest tests/test_dre2_freeze.py tests/test_dre2_freeze_trace.py -q -k "build or scratchpad or trace" -p no:cacheprovider
EXPECT: открытые на запись (w, a, r+, O_WRONLY, O_RDWR, O_TRUNC) — в `write`, не в `read`; загрузка по пути и модуль без открытия файла попадают в read; относительный `__file__` — нет; `data/fwd2/`, `data/dre_fwd/`, FREEZE не входят, перечислены в `excluded`; прочитанное и записанное .py не в files
EVIDENCE: проходят (дочерний процесс с подставным `dre2_run.main`)

## G5 `--plan` отказывает при пропуске файла из эталонного списка; `--write` отказывает при существующем
CHECK: python3 -W ignore -m pytest tests/test_dre2_freeze.py -q -k "selfcheck or cli or write_once" -p no:cacheprovider
EXPECT: пропуск need / closure_mine / файла карты / отсутствие на диске — Refusal «самопроверка»; реальный `NEED_ART` (43) требует энкодеры и X2; `--write` в существующий путь — отказ до `build`, файл не тронут; запись атомарна (ссылка на полный tmp, путь не существует до ссылки), хвостов нет
EVIDENCE: проходят

## G6 реальный `--plan` (DRE2_SLOW=1): один прогон под audit hook, чтение только
CHECK: DRE2_SLOW=1 python3 -W ignore -m pytest tests/test_dre2_freeze_trace.py -q -k real_plan -s -p no:cacheprovider
EXPECT: rc 0; «самопроверка: ok»; снимок `DRE/`, `data/dre_fwd`, `data/fwd2` до = после; `FREEZE_r3.json` нет; в files/artifacts нет `data/fwd2/`, `data/dre_fwd/`; `NEED_ART` ⊆ artifacts
EVIDENCE: 1 passed, 83,6 с (прогон `--check-arx` 79–82 с): files 308, artifacts 124, sha_code 9048bfb0…44cf; excluded `data/fwd2/manifest.jsonl`; вывод — scratchpad `frzt/plan_real.txt`, `frzt/slow_run.txt`

## G7 боевой `FREEZE_r3.json` не создан
CHECK: ls docs/otchety/harj_struct/DRE/FREEZE_r3.json
EXPECT: No such file
EVIDENCE: No such file or directory (до и после всех прогонов; autouse-сторож `guard` в каждом тесте)

## Находки (дефектов кода нет)
1. Ограничение (xfail strict `test_static_closure_misses_path_built_from_parts`): путь из частей (`Path('lib') / 'g.py'`) и `__import__` статическое замыкание не видит; закрывает только трасса и только если код исполнен в `--check-arx`. Код, не исполняемый в `--check-arx` и так загружаемый, в заморозку не попадёт (читатель `load_freeze` его не защитит).
2. `load_freeze` не проверяет ключ `v` и наличие `python` в `packages` (документ без `python` принимается) — за инструментом, не за читателем: `document` пишет оба, мутанты `doc_v`, `pkg_no_python` пойманы прямыми проверками состава.
3. `selfcheck` берёт `need=NEED_ART` по умолчанию при определении функции: подмена модульной `NEED_ART` не действует — тесты подменяют через обёртку.
4. `--ref` на отсутствующий файл тихо пропускается (closure_mine не проверяется) — по докстрингу так задумано; на боевом пути файл есть (closure_mine 307).
