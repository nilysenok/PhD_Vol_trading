# GATES — лист H5 (оформление ступени `LAD.XG5.XL6.К1`, пакет к заморозке), 04.12.2026
Основа: `docs/plany/xgb/PRAVILA.md` раздел 1, `.claude/rules/polnota.md`, шаблон `templates/GATES.md`. Корень CHECK — `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb`; перед командами `export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
Файл гейтов написан до расчёта (первая версия 04.12 11:05); EVIDENCE первый раз заполнено 11:09–11:11 MSK (G2, G3, G9 тогда были красными: в копии не было рядов `T2S2.D1`), обновлено 04.12 11:20–11:25 после досинхронизации рядов дирижёром. Формулировки CHECK / EXPECT не менялись.

## G1 — М17 dev 0,3793 и full 0,6228 `LAD.XG5.XL6.К1` воспроизводятся из рядов функциями проекта до 4 знаков
CHECK: python3 -W ignore -m models_v2.gl3v.xgbfix.h5_main --g1
EXPECT: «G1: ok», dev 0,3793, full 0,6228 (допуск 0,00005 к значениям `RESHENIE.csv`)
EVIDENCE (04.12 11:24, rc=0): `G1: ok: dev 0.379344 (запись 0.3793), full 0.622765 (запись 0.6228)` — ЗАКРЫТ

## G2 — `lest_xg5.run --check` зелёный в этой копии
CHECK: python3 -W ignore -m models_v2.gl3v.lest_xg5.run --check
EXPECT: «check: ok», код возврата 0
EVIDENCE (04.12 11:24, rc=0): `check: ok` (первый запуск 11:20: то же). Прежний красный (11:10: `NoSeries: нет файла …/D1_h5_s42.parquet`) ушёл после появления рядов — ЗАКРЫТ

## G3 — тесты `tests/test_gl3v_lest_xg5_{decide,popravka,report,series,spec}.py` зелёные
CHECK: python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_lest_xg5_decide.py tests/test_gl3v_lest_xg5_popravka.py tests/test_gl3v_lest_xg5_report.py tests/test_gl3v_lest_xg5_series.py tests/test_gl3v_lest_xg5_spec.py
EXPECT: все passed, 0 failed, 0 errors
EVIDENCE (04.12 11:24:52, 22 с): `55 passed, 13 warnings in 22.40s` (первый запуск 11:20: `55 passed, 13 warnings in 22.09s`; прежнее 11:10: 5 failed, 37 passed, 13 errors — одна причина, нет рядов D1). Тесты не правились — ЗАКРЫТ

## G4 — sha рядов в пакете совпадают с файлами; прежний `code_sha` равен `MANIFEST.json` лестницы; расширенный посчитан
CHECK: python3 -W ignore -m models_v2.gl3v.xgbfix.h5_main --g4
EXPECT: «G4: ok»: 12 файлов рядов XL6 (6 parquet + 6 json) совпали с `ZAMOROZKA.json`; code_sha прежний 1ccb7da3… равен MANIFEST.json
EVIDENCE (04.12 11:24, rc=0): `G4: ok: 12 файлов рядов XL6 совпали; code_sha прежний 1ccb7da3… = MANIFEST.json; расширенный ea7c25b9… = пересчёт` — ЗАКРЫТ

## G5 — регистрации `LAD.XG5.XL6.К0/К1` в `REESTR.csv` стоят раньше результата (`reg` до `res`)
CHECK: python3 -W ignore -m models_v2.gl3v.xgbfix.h5_main --g5
EXPECT: «G5: ok»: по обеим парам время и позиция строки `reg` меньше, чем у `res`
EVIDENCE (04.12 11:24, rc=0): `LAD.XG5.XL6.К0: reg 6240 2026-12-03T23:06:30 < res 6254 2026-12-03T23:06:42: да`; `LAD.XG5.XL6.К1: reg 6241 2026-12-03T23:06:30 < res 6255 2026-12-03T23:06:42: да`; `G5: ok` — ЗАКРЫТ

## G6 — строгий full (дата цели ≤ 31.12.2025) посчитан и показан в карточке
CHECK: grep -c "строгое" docs/plany/xgb/h5/KARTOCHKA_XL6K1.md; grep "full_strict" docs/plany/xgb/h5/h5_windows.csv
EXPECT: ≥ 1 упоминание; строки csv с М17 строгого full для `XL6K1` (ожидание по `POPRAVKA_2026.md`: 0,6232)
EVIDENCE (04.12 11:10, строка `XL6K1,full_strict,39403,0.6231621048151225,0.6374504838483849,` после перезаписи 11:22 — та же; 85 пар с целью в январе 2026 отброшены: 39488 − 39403) — ЗАКРЫТ

## G7 — тесты нового кода зелёные, мутант пойман
CHECK: python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_h5_calc.py tests/test_gl3v_xgbfix_h5_doc.py
EXPECT: все passed; тесты `*mutant*` утверждают, что мутант (копия модуля во временном каталоге теста) отличается от честного пути
EVIDENCE (04.12 11:25:15, после последней правки кода пакета): `31 passed, 13 warnings in 2.44s`; 11 тестов-мутантов прежних (7 в calc, 4 в doc) + четыре новых теста этого прохода: путь D1 через символьную ссылку (`test_real_sha_table_keeps_symlinked_d1_paths_relative_to_root`), цель 2019 рядом с фактом (`test_target_2019_next_to_fact_numbers_from_csv_and_no_evaluative_words`), условие «ряда нет» по p1, а не по `note` (`test_data_note_depends_on_series_presence_not_on_note_column`), разбиение «готово / остаётся» по статусам (`test_state_section_splits_ready_and_left_by_status`) — ЗАКРЫТ

## G8 — пакет собран, `--check` ничего не пишет и сверяет md / csv / json с пересборкой
CHECK: python3 -W ignore -m models_v2.gl3v.xgbfix.h5_main --check; shasum docs/plany/xgb/h5/* data/regen/gl3v/LEST/XG5/* до и после --check (одно и то же)
EXPECT: «check: ok», код возврата 0; sha до и после совпали
EVIDENCE (04.12 11:24, после `--write` 11:22): `check: ok`, rc=0; `cmp` снимков sha до и после — «ничего не записано»; `git status --short | md5` до и после одинаков — ЗАКРЫТ (пересчёт csv идёт уже с рядом D1)

## G9 — сравнение с `UPR8.XG5.I5` (КЛ1) и `T2S2.D1` (КЛ1): разница % и DM по окнам посчитаны для обеих баз
CHECK: python3 -c "import csv;r=list(csv.DictReader(open('docs/plany/xgb/h5/h5_dm.csv')));print(sorted({(x['ref'],x['window']) for x in r if x['dm_hln']}))"
EXPECT: обе базы `I5K1`, `D1K1` × окна full, full_strict, dev, y2022_2025, y2019
EVIDENCE (04.12 11:24): `[('D1K1', 'dev'), ('D1K1', 'full'), ('D1K1', 'full_strict'), ('D1K1', 'y2019'), ('D1K1', 'y2022_2025'), ('I5K1', 'dev'), ('I5K1', 'full'), ('I5K1', 'full_strict'), ('I5K1', 'y2019'), ('I5K1', 'y2022_2025')]`; пустых ячеек «ряда нет» в `h5_*.csv` и в карточке нет — ЗАКРЫТ

## Правки по замечаниям независимой проверки (`proverki/VERIFY_H5.md`), 04.12; гейты G10–G16 написаны до правок кода (первая версия 04.12 ≈ 12:00, EVIDENCE = pending), EVIDENCE заполнено 12:04–12:06

## G10 — тесты нового кода ловят мутантов M4 (двусторонний p = 2·p1) и M5 (ворота без буфера 3 %) на синтетике
CHECK: python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_h5_calc.py tests/test_gl3v_xgbfix_h5_pack.py -k "two_sided or gate"
EXPECT: все passed; тесты утверждают, что фрагмент мутации найден в модуле; ворота при цели 0,93 = 0,9021, не 0,93; двусторонний p обратной строки ≤ 1
EVIDENCE (04.12 12:06, rc=0): `6 passed, 45 deselected` — `test_p_two_sided_known_answers_and_both_directions`, `test_mutant_two_sided_p_equals_2_p1_is_caught`, `test_mutant_two_sided_p_max_instead_of_min_is_caught`, `test_gate_is_target_with_3pct_buffer`, `test_mutant_gate_without_buffer_is_caught` и `test_gate_*` из пакета. Мутант M4 «2·p1» даёт у обратной пары p двуст. > 1 и расходится с 2·p обр.; мутант M5 «ворота = цель» даёт 0,93 вместо 0,9021. Двусторонний p в проекте не определён (`stat/final_stat.py`: «двусторонний p не используется»), определение — 2·min(p1, 1 − p1) (PRAVILA п. 0.9; у Стьюдента p обр. = 1 − p1), вынесено в `h5_calc.p_two_sided` — ЗАКРЫТ

## G11 — синтетические тесты (без рядов проекта) ловят мутантов M1 (первое зерно вместо среднего потерь), M2 (строгое окно по дате прогноза), M7 (dev по году прогноза)
CHECK: python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_h5_calc.py -k "mutant and (seed or strict or dev)"
EXPECT: все passed (мутант отличается от честного пути и падает на известном ответе)
EVIDENCE (04.12 12:05, rc=0): `4 passed, 24 deselected` — `test_mutant_first_seed_instead_of_mean_of_losses_is_caught` (M1, два зерна с известным ответом), `test_mutant_strict_by_forecast_date_is_caught` (M2, граничные даты 24.12 → цель 2026 и 29.12 → цель 31.12.2025), `test_mutant_dev_by_forecast_year_is_caught` (M7, пара 28.12.2021 с целью в 2022; ключи dev-панели подменены `monkeypatch` по правилу t⁺ ≤ 31.12.2021) и прежний `test_mutant_strict_uses_full_frames_is_caught`. Все без рядов проекта: `-k "not real"` по calc — `26 passed, 2 deselected` — ЗАКРЫТ

## G12 — расширенный `code_sha` по замыканию импортов расчёта ступени: `t2/core.py`, `t2/spec.py` входят; три значения code_sha (прежний, расширенный, по замыканию) в пакете; перечень файлов — в `ZAMOROZKA.json`
CHECK: python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_h5_pack.py -k closure; python3 -c "import json;z=json.load(open('docs/plany/xgb/h5/ZAMOROZKA.json'));f=[r['file'] for r in z['code_files_closure']];print('models_v2/gl3v/t2/core.py' in f,'models_v2/gl3v/t2/spec.py' in f,len(f),z['code_sha_old'][:8],z['code_sha_ext'][:8],z['code_sha_closure'][:8])"
EXPECT: tests passed; `True True <N> 1ccb7da3 ea7c25b9 <новое>`
EVIDENCE (04.12 12:05, rc=0): `8 passed, 15 deselected`; `True True 124 1ccb7da3 ea7c25b9 bcd6ffc1` (полное значение — `ZAMOROZKA.json`, `code_sha_closure`). Замыкание — статический разбор `ast` от `lest_xg5.run` и `lest_xg5.report`, 124 файла `models_v2/gl3v/**`, включая импорты внутри функций; верхняя оценка (не каждый файл исполняется на каждом пути), без пропусков. Мутанты замыкания (функциональные и относительные импорты, `from пакет import модуль`, `__init__.py` пакетов, sha без содержимого) пойманы на синтетическом дереве — ЗАКРЫТ

## G13 — в пакете sha256 файла порядка строк `data/regen/gl3v/T2/x0_order.parquet`, версия xgboost и фраза о зависимости побитной воспроизводимости; G4 проверяет их
CHECK: python3 -W ignore -m models_v2.gl3v.xgbfix.h5_main --g4; grep -c "x0_order" docs/plany/xgb/h5/ZAMOROZKA.md
EXPECT: «G4: ok» с замыканием и порядком строк; ≥ 1 упоминание
EVIDENCE (04.12 12:04, rc=0): `G4: ok: 12 файлов рядов XL6 совпали; code_sha прежний 1ccb7da3… = MANIFEST.json; расширенный ea7c25b9… = пересчёт; по замыканию bcd6ffc1… (124 файлов, в том числе t2/core.py и t2/spec.py) = пересчёт; порядок строк ecd1abfc… и xgboost 2.1.4 = текущие`; `grep -c x0_order ZAMOROZKA.md` = 3; фраза о зависимости побитной воспроизводимости от файла порядка строк и версии xgboost — в разделе 4 `ZAMOROZKA.md` и в `reproducibility_note` json; `test_g4_closure_clean_on_package_and_catches_changes` — ЗАКРЫТ

## G14 — заготовка строки `VERIFY_STATUS_ITOG.csv`: имя файла проверки точно `docs/plany/xgb/proverki/VERIFY_H5.md`; вердикт «воспроизведено с замечаниями»; sha256 файла считает генератор; `--check` называет изменение файла проверки понятной строкой
CHECK: python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_h5_pack.py -k verify; grep -c "VERIFY_h5" docs/plany/xgb/h5/ZAMOROZKA.md docs/plany/xgb/h5/ZAMOROZKA.json
EXPECT: tests passed; 0 вхождений прежнего написания в заготовке (в разделе 8 остаётся одно вхождение — дословная цитата замечания 4 проверяющего о прежнем написании)
EVIDENCE (04.12 12:05, rc=0): `9 passed, 14 deselected`; `grep -c VERIFY_h5`: ZAMOROZKA.md 1 (цитата замечания 4), ZAMOROZKA.json 0; в заготовке: `LAD.XG5.XL6.К1,воспроизведено с замечаниями,4dae265f…,<ДД.ММ ЧЧ:ММ — время записи строки дирижёром>,"docs/plany/xgb/proverki/VERIFY_H5.md: …"`; `h5_main --verify`: `verify: ok: sha256 файла … равен записанному в h5_verify.csv`; `test_check_names_changed_verify_file_first` + мутант «`--check` без проверки дрейфа» пойман; время строки — вносит дирижёр при записи — ЗАКРЫТ

## G15 — раздел «Независимая проверка» в `ZAMOROZKA.md` собран из `h5_verify.csv`: вердикт, что проверено, что не проверено, замечания; вписанных руками чисел нет
CHECK: python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_h5_doc.py -k verify; grep -n "Независимая проверка" docs/plany/xgb/h5/ZAMOROZKA.md
EXPECT: tests passed; раздел есть
EVIDENCE (04.12 12:05, rc=0): `3 passed, 16 deselected`; `145:## 8. Независимая проверка H5` (вердикт, первые абзацы разделов проверки и таблица «автор — проверяющий» дословно, «Что не проверено» и «Замечания» дословно; числа — только цитаты файла проверки); мутант «не проверено берётся из замечаний» пойман; подмена строки csv доходит до текста — ЗАКРЫТ

## G16 — `h5_main --check` rc 0 и ничего не пишет; тесты листа зелёные; `lest_xg5.run --check` ok; числа карточки не изменились (построчная сверка csv до / после)
CHECK: python3 -W ignore -m models_v2.gl3v.xgbfix.h5_main --check; python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_h5_calc.py tests/test_gl3v_xgbfix_h5_doc.py tests/test_gl3v_xgbfix_h5_pack.py; python3 -W ignore -m models_v2.gl3v.lest_xg5.run --check; сверка csv снимка до правок и после
EXPECT: «check: ok»; passed; «check: ok»; изменённых строк прежних csv 0, KARTOCHKA_XL6K1.md побайтно равна
EVIDENCE (04.12 12:04–12:06): `h5_main --check`: `check: ok`, rc=0, shasum файлов `docs/plany/xgb/h5` и `data/regen/gl3v/LEST/XG5` до и после совпали («ничего не записано»); `pytest` трёх файлов: `70 passed, 13 warnings` (было 31); `lest_xg5.run --check`: `check: ok`, rc=0. Сверка снимка каталога до правок кода (≈ 11:58, копия в scratchpad) и после `--write` 12:02 (`cmp`): 13 из 13 прежних csv (`h5_windows, h5_years, h5_tickers, h5_dm, h5_b2, h5_b2_reject, h5_complexity, h5_spec, h5_sha, h5_code, h5_reestr, h5_parity, h5_gotovnost`) и `KARTOCHKA_XL6K1.md` — побайтно равны; `h5_summary.csv`: первые 31 строка те же, добавлено 6 строк (code_sha_closure, closure_n_files, closure_entries, x0_order_path, x0_order_sha256, xgboost_version); изменены `ZAMOROZKA.md` и `ZAMOROZKA.json` (новые разделы и ключи, строка статуса); новые csv `h5_closure.csv`, `h5_verify.csv`. Числа не изменились — ЗАКРЫТ (`git status` целиком в этот момент менялся от параллельных листов h22 / razl / spec / tabl28 в той же копии, в каталогах других листов; каталоги h5 и LEST/XG5 — без изменений)

## ABANDON (только с причиной; гейт не удалять и не переписывать)

## Реестр
закрыто 16 из 16 (G1–G16); ABANDON: 0; pending: 0
