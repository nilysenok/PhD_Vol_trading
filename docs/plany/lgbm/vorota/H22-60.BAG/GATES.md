# GATES — В18-BAGF: инструмент ворот full для H22-60.BAG и H22-60.BAGK1, kodir (автор), 05.12.2026, начато 13:35, закрыто 14:15 (`date`)

Пакет: `models_v2/gl3v/lgbm_h22bagf/` (новый; `lgbm_h22bag` не правится). `R` = `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`. `--gate` на настоящих данных не запускался ни разу. Финальный sha замыкания: `a51fa1f45be6bf0a5882ebf2bc3a79dd28bd773078b4a1fd35f7de46cf8a25d6`.

## G1 — dev-ряд BAG воспроизведён путём ворот (матрица окна, шаги, слои, календарь PIT тем же кодом) с max |Δ ln F| ≤ 1e-12, М17 dev 0,459742
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22bagf --dev-equal --cand H22-60.BAG --data-root R
EXPECT: rc 0; max |Δ ln F| = 0.0 (≤ 1e-12); М17 dev 0.459742 (допуск 6e-7); отметка записана
EVIDENCE: «dev-equal H22-60.BAG: строк 21097, max |Δ ln F| = 0.0, побитно: да; М17 dev 0.459742 (записано 0.459742); по зёрнам 42: 0.464494, 43: 0.460262, 44: 0.455301; sha кода a51fa1f4…25d6», отметка записана (14:01:23), rc 0

## G2 — то же для BAGK1 (слой K1 поверх), М17 dev 0,442653
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22bagf --dev-equal --cand H22-60.BAGK1 --data-root R
EXPECT: rc 0; max |Δ ln F| ≤ 1e-12; М17 dev 0.442653; отметка записана
EVIDENCE: «dev-equal H22-60.BAGK1: строк 21097, max |Δ ln F| = 0.0, побитно: да; М17 dev 0.442653 (записано 0.442653); по зёрнам 42: 0.447148, 43: 0.443487, 44: 0.438148; sha кода a51fa1f4…25d6», отметка записана (14:01:48), rc 0

## G3 — `--sha` печатает 64 hex, стабилен после последней правки кода (отметки G1, G2 записаны для него)
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22bagf --sha (до и после dev-equal); code_sha256 в обеих отметках
EXPECT: одинаковая строка из 64 hex; совпадает с code_sha256 в отметках
EVIDENCE: a51fa1f45be6bf0a5882ebf2bc3a79dd28bd773078b4a1fd35f7de46cf8a25d6 дважды; code_sha256 в DEV_EQUAL_OK.H22-60.BAG.json и DEV_EQUAL_OK.H22-60.BAGK1.json — a51fa1f45be6bf0a… (то же)

## G4 — `--check` до ворот (dev-проверка артефактов) для обеих версий
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22bagf --check --cand H22-60.BAG (и H22-60.BAGK1)
EXPECT: «check(dev): OK», rc 0
EVIDENCE: «check(dev): OK», rc 0 — обе версии

## G5 — отказы `--gate` до чтения и записи (нет строки / другой sha / статус / строка другой версии / повтор / замок другого sha / отказ / нет отметки / отметка другого sha / dev-ряд изменён после отметки / нет dev-ряда / календарь / BAGK1 без членов) и мутант «замок после чтения»; CLI отказывает на неизвестных аргументах
CHECK: python3 -m pytest -q tests/test_gl3v_lgbm_h22bagf.py (тесты `refusals` ×14, `lock_written_before…`, `cli_unknown…`)
EXPECT: passed
EVIDENCE: 33 passed во всём файле (6:19 вместе с h22bag и охраной: 58 passed, 5 failed — только охрана, см. G11)

## G6 — `--gate` на синтетике: известный ответ базы, результат (М17 full независимо пересчитан, по годам 2017–2025, по зёрнам), `--check` ничего не пишет и ловит подмену, повтор отказывается
CHECK: тот же запуск, `test_gate_end_to_end_known_answer_result_tables_and_check_reads_only`
EXPECT: passed
EVIDENCE: passed (480 обучений, ряд < 2026-03-02, m17_full = независимый пересчёт rel 1e-12, tree до/после check совпал, подмена ячейки → check rc 1)

## G7 — возобновляемость: прерванное обучение продолжается, готовые модели не пересчитываются, результат побитно тот же
CHECK: `test_resume_after_interrupt_trains_only_missing_models_and_gives_identical_result`, `test_pool_equals_inline_with_real_lightgbm_and_resumes` (настоящий LightGBM, fork-процессы = один процесс побитно)
EXPECT: passed
EVIDENCE: passed (прервано на 150-й модели → готово 149 → второй запуск обучил 331; ряд f и f_s43 равны ряду без прерывания)

## G8 — BAGK1 переиспользует обученные члены (обучений нет, матрица не читается), отдельное открытие; до BAG и после отказа BAG — отказ
CHECK: `test_k1_reuses_trained_members_without_training_and_is_separate_opening`, `test_k1_refused_before_bag_and_after_bag_failure`
EXPECT: passed
EVIDENCE: passed (0 вызовов обучения; f BAGK1 = layer.apply(f BAG, g2) побитно)

## G9 — усреднение по B — известный ответ; мутанты «прореживание по строкам» и «шаг 2021 ≠ dev на общих строках» ловятся; предикат даты (≥ 2026-03-02) на матрице обучения
CHECK: `test_average_over_b_known_answer…`, `test_thinning_blocks_by_date…`, `test_step2021_mutant…`, `test_future_row_in_training_matrix…`, `test_matrix_window_predicate_dev_equality_and_mutants`
EXPECT: passed
EVIDENCE: passed (остановка после группы шага 2021: 96 моделей из 480; матрица full: даты ≤ 2026-02-27, dev-вариант = матрице В17-BAG побитно; без предиката — отказ)

## G10 — dev-equal ловит подмену ряда, эталона и М17; одиночные реализации на full не считаются и не печатаются
CHECK: `test_dev_equal_catches_substituted_raw_series_reference_and_m17`, `test_gate_prints_and_records_no_single_realizations_on_full`
EXPECT: passed
EVIDENCE: passed; плюс мутации в боевом коде (отдельный прогон, файлы восстановлены из копии, diff пуст): снять проверку шага 2021 / `have` при возобновлении / проверку прореживания / сверку dev-части / сверку sha в предусловиях / слой K1 — упали resume, step2021, dev_part, thinning, pool, refusals[wrong_sha], dev_equal[BAGK1]

## G11 — все тесты листа и охраны ворот: красный охраны — только из-за отсутствия строк BAG / BAGK1 в VOROTA.csv (ожидаемо)
CHECK: python3 -m pytest -q tests/test_gl3v_lgbm_h22bagf.py tests/test_gl3v_lgbm_h22bag.py tests/test_gl3v_lgbm_vorota_sha.py
EXPECT: первые два файла зелёные; в третьем падают только тесты «открытые ворота / мутанты пакета»
EVIDENCE: 58 passed, 5 failed: test_opened_gates_found, мутанты пакетов lgbm_h22bagf / lgbm_h22f / lgbm_h22g, мутант m17.py — все из-за отсутствия строк (BAG / BAGK1 не «открыты»)

## G12 — охрана с имитацией строк VOROTA.csv и результатов зелёная
CHECK: копия теста охраны в каталоге сессии с подложенными строками BAG / BAGK1 (sha из `--sha`) и результатами
EXPECT: passed
EVIDENCE: 17 passed in 66.40s

## G13 — `lgbm_h22bag` не тронут: `--check` остаётся OK, git status по пакету пуст
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22bag --data-root R --check; git status --short models_v2/gl3v/lgbm_h22bag
EXPECT: «check: OK»; изменений нет
EVIDENCE: «check: OK» (М17 dev BAG 0.459742, BAGK1 0.442653); git status по пакету пуст (изменён только tests/test_gl3v_lgbm_vorota_sha.py)

## G14 — `--gate` не запускался: нет замков, рядов full, VOROTA_REZULTAT
CHECK: ls data/regen/gl3v_lgbm/h22bag/vorota/ docs/plany/lgbm/vorota/H22-60.BAG
EXPECT: нет GATE_STARTED.*, *.full.*, VOROTA_REZULTAT.*
EVIDENCE: только DEV_EQUAL_OK.H22-60.BAG.json, DEV_EQUAL_OK.H22-60.BAGK1.json; в docs — GATES.md, OTCHET_V18_BAGF.md

## G15 — файл кода ≤ 500 строк; отчёт `OTCHET_V18_BAGF.md` написан
CHECK: wc -l models_v2/gl3v/lgbm_h22bagf/*.py tests/test_gl3v_lgbm_h22bagf.py
EXPECT: каждый ≤ 500
EVIDENCE: максимум — тест, 431 строка; модули 6…125

## ABANDON (только с причиной; гейт не удалять и не переписывать)
нет

## Реестр
закрыто 15 из 15; ABANDON: 0; pending: 0
