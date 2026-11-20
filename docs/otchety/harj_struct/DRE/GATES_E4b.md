# GATES — лист E4b (склад K, W8/W9, склад wdr, DRe/DRr, запись `dre-fwd-1`, бегун), kodir-3, 20.11.2026

Спецификация: `DRE/SPEC_E2_E4.md` разд. 2–7. Владение: `models_v2/s19/dre2_top.py`, `dre2_vypusk.py`, `dre2_run.py`, этот файл. Скрипты проверки — scratchpad `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/e4b/` (`python3 -W ignore <скрипт>`, rc 0, строка `ok`). Боевые `data/dre_fwd/vypusk/*` и замок не создаются; пробы записи — во временном каталоге.
Метки: [ARX] побитно на архиве (cut 2026-11-10); [PIT] обрезка по d 18:40; [OTK] отказ до записи; [CHK] только чтение.
Полная цепочка E2/E3/E4a (шаги 2–10 `issue`) на момент сдачи: `dre2_nodes.py` отсутствует; шаги 2–10 проверены на подставных листах (`fakes.py`, сохранённые ряды), а не на реальных E3/E4a.

## G1 [ARX] E4b-ARX1: склад K и кадр
CHECK: python3 -W ignore g1_k.py
EXPECT: `k_store_at(2026-11-10, Src(), k1_by_target())` = `wk_store.npz` по каждому ключу `wk_data.ARR` побитно (3124 сессии); `k_frame(rck, st)` = `wk_walk.load()` побитно по ключам; мутант K1 (+1e-7) отказан; ok
EVIDENCE: rc 0; «склад K без arch: 1.6 с», `g1 ok`

## G2 [ARX] E4b-ARX2: W8-U1 и W9-U1n
CHECK: python3 -W ignore g2_w9.py
EXPECT: первые 2198 строк `w9_at(rck, st, W1-A1)` = `W8-U1.parquet`, `W9-U1n.parquet` (exact, все колонки и dtype); результат при lnT = NaN равен результату при сохранённом W6-Q2 побитно; `_prop_bad` = []; ok
EVIDENCE: rc 0; `w9_at: 0.1 с`, `g2 ok` (W8-U1, W9-U1n exact; lnT NaN = сохранённый W6-Q2 exact)

## G3 [ARX] E4b-ARX3: склад wdr
CHECK: python3 -W ignore g3_wdr.py
EXPECT: `wdr_store_at(2026-11-10, Src(), arch)` = `wdr_store.npz` побитно, `store_sha` = `wdr_walk.STORE_SHA`; архив ≤ 2026-11-06 + две новые сессии через `build_prep(sessions=…)` = полный склад побитно; ok
EVIDENCE: rc 0; «2 новые сессии: 1.5 с; новых сессий: 2», `g3 ok`; мутант rv архива отказан. Первый прогон выявил ошибку моей сверки дат (ms против ns в `DatetimeIndex.equals`) — исправлено в `dre2_top._same(..to_numpy(ns))`

## G4 [ARX] E4b-ARX4: DRe, DRr
CHECK: python3 -W ignore g4_dr.py
EXPECT: первые 2198 строк `dr_at("wdre")`, `dr_at("wdrr")` = `W15-DRe.parquet`, `W15-DRr.parquet` (exact); `_prop_bad` = []; `dr_frame` = `wdr_walk.frame` побитно по ключам; ok
EVIDENCE: rc 0; wdre, wdrr = сохранённым; то же сквозь склады, построенные E4b (`k_store_at` без arch + `wdr_store_at` без arch, `store_sha` = STORE_SHA); `g4 ok 5.4 с`

## G5 [PIT] E4b-PIT1: порча баров после d 18:40
CHECK: python3 -W ignore g5_pit.py
EXPECT: порча баров SBER после cut (`hp_har.corrupt_after`, без обрезки в источнике) не меняет строки ≤ cut у складов K и wdr (побитно) при cut 2026-06-30, 2024-03-15, 2022-04-29; мутант «порча на 10 дней раньше» обнаруживается; ok
EVIDENCE: rc 0; три среза (3029, 2448, 1974 сессий) ok; `g5 ok`. Проверена причинность построителей K и wdr; порча баров IMOEX и 16 бумаг — зона E3 (E3-PIT1)

## G6 [PIT] E4b-PIT2: заглушка строки выпуска и «закрыто + 1»
CHECK: python3 -W ignore g6_stub.py
EXPECT: добавленная строка выпуска с rv = 1,0 и 7,0 даёт побитно одинаковые выходы W8, W9, DRe, DRr на всех колонках, кроме `rv`; строки 0..i = сохранённым (до месяца i побитно, внутри усечённого месяца ≤ 1e-12 отн.); мутант t⁺ строки выпуска := d отказывает или меняет результат; ok
EVIDENCE: rc 0; 5 кадров (i = 2192, 2195, 1959, 1363, 2197); заглушка 1,0 = 7,0 побитно; мутант пойман; «max отн. расхождение усечённого месяца с сохранённым: 1.87e-16»; `g6 ok, сверок префикса 20`. Отдельно (`dbg_ext.py`): продление кадра на одну строку (2199 строк) — первые 2198 строк всех четырёх рядов побитно равны сохранённым

## G7 [OTK] E4b-OTK1: запись только после шага 15; повтор d
CHECK: python3 -W ignore g7_otk.py
EXPECT: отказ любого звена (подложенный) → в журнале только строка `нет выпуска`, `nodes/*` не созданы; отказ шага 15 (искажена архивная строка) — то же; повтор d тем же содержимым — no-op; иным — отказ; мутант «запись до проверок» ловится; ok
EVIDENCE: rc 0; A ok, D ok, B ok (nodes / w5 / rck / шаг 15), C ok (мутант оставляет nodes), E ok; `g7 ok`. Ошибка пробы (не кода): первое «отказ шага 15» ломало цепочку до шага 15 (NaN в F) — заменено искажением архивной строки

## G8 [OTK] E4b-OTK2: `--open`
CHECK: python3 -W ignore g8_open.py
EXPECT: отказ без `FREEZE_r3.json`, при чужом sha замыкания, без «да», при существующем замке, при модуле `models_v2/s19/*` или `scripts/fwd/otkrytie_raschet.py` вне заморозки, при версиях пакетов ≠ заморозке или их отсутствии, при изменённой после замка заморозке, выпуск без замка; успех на синтетической заморозке; ok
EVIDENCE: rc 0; 12 отказов с причинами, успех `written`, `g8 ok`. Формат `FREEZE_r3.json` принят мной (см. отчёт) — координатору подтвердить

## G9 [OTK] E4b-OTK3: sha входов только по дням ≤ d
CHECK: python3 -W ignore g9_sha.py
EXPECT: файл дня d + 1 не меняет `sha_inputs` строки d; sha содержимого `nodes/*` — по строкам до d (повтор и `--check` дают тот же sha); ok
EVIDENCE: rc 0; `g9 ok`; в потоке — g7 A (повтор d после записи строки d даёт ту же строку). Ошибка, найденная пробой: sha файла `nodes/*` менялся от записи строки d — заменён на sha строк до d

## G10 статус даты и формат
CHECK: python3 -W ignore g10_status.py
EXPECT: таблица 10 случаев (пт 19:14 → prospective; сб 09:50 и позже → retro; будни до 06:50 t⁺ → prospective, после → retro; код ≠ заморозке → retro); `delay_min` = 24,0; ключи писателя (строка выпуска и отказа) = `KEYS`; лишний/пропавший ключ и F не конечен / ≤ 0 → отказ; ok
EVIDENCE: rc 0; `g10 ok: 10 случаев статуса, ключи писателя = KEYS`

## G11 [CHK] E4b-CHK: `--check` читает
CHECK: python3 -W ignore g11_chk.py
EXPECT: `check(d)` идёт тем же `issue(d, write=False)`; снимок sha временного дерева до и после равен (до записи и после); подмена входа F_A даёт расхождение; мутант «check пишет» ловится; ok
EVIDENCE: rc 0; `g11 ok: check читает (снимок равен), подмена входа и мутант «check пишет» пойманы`

## G12 E4b-TIME: журнал времени
CHECK: python3 -W ignore g12_time.py
EXPECT: строка `dre2-runlog-1` содержит ключи 16 шагов (секунды; 16 — None у `--check-arx`, записи нет); боевой `--check-arx` rc 0, печатает `ok`, не создаёт файлов в `data/dre_fwd`
EVIDENCE: rc 0; `g12 ok`; боевой `--check-arx`: «E4b: w8, w9, dre, drr exact; 11_k_store 1.5 с, 12_w9 0.06 с, 13_wdr_store 1.5 с, 14_dr 0.09 с; полная цепочка пропущена — нет dre2_nodes», `ok`

## G13 стиль
CHECK: python3 g13_style.py
EXPECT: файлы ≤ 500 строк; в `dre2_{top,vypusk,run}.py` нет `LAST_SESSION`, `CHECKPOINT`, `ALL_TRIALS`, `python3 -c`; запись только через `dre2_io` и во временный файл W5-G; py_compile ok
EVIDENCE: rc 0; dre2_top 178, dre2_vypusk 190, dre2_run 361 строк; `g13 ok`

## ABANDON
(нет). Не проверено на реальных листах: шаги 2–10 `issue`, `--retro` (нужны `dre2_nodes`, реальные E3/E4a), запись `nodes/*` по схеме E3 (ключи `date` у k23 и `d` у cfg8 — предположение), реальный `FREEZE_r3.json`.

## Правка стыка E3 (20.11)
`chain(cut, deps, T, paths)` вызывает `nodes_at(cut, src, pit, nodes_dir=paths.nodes)`; `arch_end_d` не передаётся (умолчание `arch_end()` по контракту E3). EVIDENCE: `--check-arx` rc 0, «полная цепочка: ok». Тесты: 107 passed, 14 failed — все `TypeError: nodes_at() got an unexpected keyword argument 'nodes_dir'` из фейка `tests/dre2_fakes.py:74` (закрепил прежнюю сигнатуру; тесты не правились, нужна правка фейка тестировщиком).
N2 `t_plus_changed`: остаётся `False` в `record_of` (SPEC 2.3 требует фактический следующий канонический день, который при выпуске d ещё неизвестен — читать данные позже d нельзя). Флаг вычисляется при оценке после закрытия пары (сравнение фактического t⁺ из календаря с `t_plus_exp` записи); в записи выпуска не пишется.

## Правки по VERIFY_E (20.11)
Формат `FREEZE_r3.json`: `{"v": "dre-freeze-r3", "files": {путь: sha256}, "artifacts": {путь: sha256}?, "packages": {...}, "sha_code": ...?}`; пути от корня репозитория. `load_freeze` сверяет каждый файл из `files` и каждый артефакт из `artifacts` (отсутствие или иной sha — отказ до чтения цен и записи); `models_v2/s19/*.py` и `scripts/fwd/otkrytie_raschet.py` обязаны присутствовать в `files`. `sha_code` — по `files` (артефакты в него не входят).
1. `sha_inputs`: календарь r3 хэшируется только по строкам с `announced_at` ≤ d 18:40 (ключ `…r3.csv[announced<=d18:40]`, sha от `to_csv` разобранной таблицы): дозапись строк с более поздним объявлением строку d не меняет; `nodes/*` — по строкам < d; источник — `files_used(d)` (≤ d).
2. Время: `started_at` (новый ключ `dre-fwd-1`, в `TIME_KEYS`) — начало `issue()`; `issued_at` — по часам в `record_of` после шагов 1–15 непосредственно перед сборкой строки (если `now` не задан); отказная строка берёт `issued_at` в момент отказа.
3. Статус: `first_session_start(d, t⁺, cal)`: сб/вс — сессия 09:50, если в календаре r3 есть `weekend_trading` с `announced_at` ≤ d 18:40; иначе граница — 06:50 t⁺; календарь не передан — консервативно сессия.
CHECK: python3 -W ignore -m models_v2.s19.dre2_run --check-arx
EXPECT: rc 0, «полная цепочка: ok»
EVIDENCE: rc 0; «check-arx полная цепочка: ok», `ok`. Тесты `test_dre2_vypusk*.py`, `test_dre2_run*.py` ожидаемо красные до правки тестировщиком (ключ `started_at`, `nodes_dir` у фейка, мутанты по тексту).

## Реестр
закрыто 13 из 13 на момент листа; после правки стыка E3 (20.11) — ПЕРЕДАЧА: 14 тестов (`test_dre2_run_issue.py` 9, `test_dre2_run_mut.py` 5) красные из-за фейка `tests/dre2_fakes.py:74` без аргумента `nodes_dir`; тесты автором не правятся, нужна правка фейка тестировщиком. ABANDON: 0
